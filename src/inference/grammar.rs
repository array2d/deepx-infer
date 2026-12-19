use anyhow::{Result, ensure};
use regex_automata::{
    Anchored, Input,
    dfa::{Automaton, StartKind, dense},
    nfa::thompson,
};
use regex_syntax::hir::{Hir, Look};
use std::{
    cell::OnceCell,
    collections::{HashMap, VecDeque},
    rc::Rc,
};
use tokenizers::{Tokenizer, decoders::DecoderWrapper, pre_tokenizers::byte_level::ByteLevel};

type Tokens = Vec<(u32, Vec<u8>)>;

#[derive(Default)]
pub(super) struct Vocabulary {
    tokens: OnceCell<Tokens>,
    compiled: Option<(String, Rc<[State]>)>,
}

fn vocabulary(tokenizer: &Tokenizer, stops: &[u32]) -> Tokens {
    let alphabet = ByteLevel::alphabet();
    let mut codes = HashMap::new();
    let mut extra = 256;
    for byte in 0..=u8::MAX {
        let character = if alphabet.contains(&char::from(byte)) {
            char::from(byte)
        } else {
            extra += 1;
            char::from_u32(extra - 1).unwrap()
        };
        codes.insert(character, byte);
    }
    let added = tokenizer.get_added_tokens_decoder();
    let mut tokens: Tokens = tokenizer
        .get_vocab(true)
        .into_iter()
        .filter(|(text, id)| {
            !text.is_empty()
                && !stops.contains(id)
                && !added.get(id).is_some_and(|token| token.special)
        })
        .map(|(text, id)| {
            let bytes = text
                .chars()
                .map(|c| codes.get(&c).copied())
                .collect::<Option<_>>()
                .unwrap_or_else(|| text.into_bytes());
            (id, bytes)
        })
        .collect();
    tokens.sort_unstable_by_key(|(id, _)| *id);
    tokens
}

fn expression(pattern: &str) -> Result<dense::DFA<Vec<u32>>> {
    let expression = Hir::concat(vec![regex_syntax::parse(pattern)?, Hir::look(Look::End)]);
    let machine = thompson::Compiler::new()
        .configure(thompson::Config::new().nfa_size_limit(Some(1 << 20)))
        .build_from_hir(&expression)?;
    let config = dense::Config::new()
        .start_kind(StartKind::Anchored)
        .dfa_size_limit(Some(1 << 20))
        .determinize_size_limit(Some(1 << 22));
    Ok(dense::Builder::new()
        .configure(config)
        .build_from_nfa(&machine)?)
}

pub(super) fn validate(pattern: &str) -> Result<()> {
    expression(pattern).map(drop)
}

struct State {
    transitions: Vec<(u32, usize)>,
    minimum: usize,
}

pub(super) struct Grammar {
    states: Rc<[State]>,
    current: usize,
    stops: Vec<u32>,
    remaining: usize,
    pending: Vec<u8>,
}

impl Vocabulary {
    pub(super) fn grammar(
        &mut self,
        configuration: &super::Configuration,
        tokenizer: &Tokenizer,
        plan: &super::Plan,
    ) -> Result<Option<Grammar>> {
        let pattern = &configuration.grammar;
        if pattern.is_empty() {
            return Ok(None);
        }
        ensure!(
            matches!(tokenizer.get_decoder(), Some(DecoderWrapper::ByteLevel(_))),
            "grammar requires a byte-level decoder"
        );
        let tokens = self
            .tokens
            .get_or_init(|| vocabulary(tokenizer, &plan.stops));
        ensure!(
            tokens
                .last()
                .is_some_and(|(id, _)| (*id as usize) < plan.vocabulary)
                && plan.stops.iter().all(|&id| (id as usize) < plan.vocabulary),
            "grammar vocabulary mismatch"
        );
        let states = match &self.compiled {
            Some((key, states)) if key == pattern => Rc::clone(states),
            _ => {
                let states = Grammar::compile(pattern, tokens)?;
                self.compiled = Some((pattern.clone(), Rc::clone(&states)));
                states
            }
        };
        Grammar::new(states, &plan.stops, configuration.maximum_new_tokens).map(Some)
    }
}

impl Grammar {
    fn compile(pattern: &str, tokens: &Tokens) -> Result<Rc<[State]>> {
        let machine = expression(pattern)?;
        let start = machine.start_state_forward(&Input::new(b"").anchored(Anchored::Yes))?;
        let mut indices = HashMap::from([(start, 0)]);
        let mut queue = VecDeque::from([start]);
        let mut states = Vec::new();
        let mut predecessors = vec![Vec::new()];
        let mut accepting = VecDeque::new();
        let mut edges = 0;
        while let Some(source) = queue.pop_front() {
            let index = states.len();
            ensure!(
                (index + 1) * tokens.len() <= 1 << 25,
                "grammar compilation limit exceeded"
            );
            let mut transitions = Vec::new();
            for (token, bytes) in tokens {
                let mut next = source;
                for &byte in bytes {
                    next = machine.next_state(next, byte);
                    if machine.is_dead_state(next) {
                        break;
                    }
                }
                if machine.is_dead_state(next) {
                    continue;
                }
                let count = indices.len();
                let destination = *indices.entry(next).or_insert_with(|| {
                    queue.push_back(next);
                    predecessors.push(Vec::new());
                    count
                });
                edges += 1;
                ensure!(edges <= 1 << 21, "grammar token graph too large");
                transitions.push((*token, destination));
                if predecessors[destination].last() != Some(&index) {
                    predecessors[destination].push(index);
                }
            }
            let minimum = if machine.is_match_state(machine.next_eoi_state(source)) {
                accepting.push_back(index);
                0
            } else {
                usize::MAX
            };
            states.push(State {
                transitions,
                minimum,
            });
        }
        while let Some(next) = accepting.pop_front() {
            for &previous in &predecessors[next] {
                if states[previous].minimum == usize::MAX {
                    states[previous].minimum = states[next].minimum + 1;
                    accepting.push_back(previous);
                }
            }
        }
        Ok(states.into())
    }

    fn new(states: Rc<[State]>, stops: &[u32], remaining: usize) -> Result<Self> {
        ensure!(
            !stops.is_empty() && states[0].minimum != usize::MAX && states[0].minimum <= remaining,
            "grammar cannot finish within token budget"
        );
        Ok(Self {
            states,
            current: 0,
            stops: stops.to_vec(),
            remaining,
            pending: Vec::new(),
        })
    }

    pub(super) fn candidates(&self, result: &mut Vec<usize>) {
        let state = &self.states[self.current];
        result.extend(
            state
                .transitions
                .iter()
                .filter(|(_, next)| self.states[*next].minimum < self.remaining)
                .map(|(token, _)| *token as usize),
        );
        if state.minimum == 0 {
            result.extend(self.stops.iter().map(|&token| token as usize));
        }
    }

    pub(super) fn append(&mut self, vocabulary: &Vocabulary, token: u32, output: &mut String) {
        let tokens = vocabulary.tokens.get().unwrap();
        let index = tokens.binary_search_by_key(&token, |(id, _)| *id).unwrap();
        self.pending.extend_from_slice(&tokens[index].1);
        if let Ok(text) = std::str::from_utf8(&self.pending) {
            output.push_str(text);
            self.pending.clear();
        }
    }

    pub(super) fn advance(&mut self, token: u32) {
        self.remaining -= 1;
        if !self.stops.contains(&token) {
            let transitions = &self.states[self.current].transitions;
            let index = transitions
                .binary_search_by_key(&token, |(id, _)| *id)
                .unwrap();
            self.current = transitions[index].1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn choices(grammar: &Grammar) -> Vec<usize> {
        let mut choices = Vec::new();
        grammar.candidates(&mut choices);
        choices
    }

    #[test]
    fn accepting_paths_fit_the_remaining_budget() -> Result<()> {
        let tokens = vec![
            (0, vec![b'a']),
            (1, vec![b'b']),
            (2, b"ab".to_vec()),
            (3, b"aba".to_vec()),
        ];
        let states = Grammar::compile("a+b", &tokens)?;
        let mut long = Grammar::new(Rc::clone(&states), &[4, 5], 2)?;
        let short = Grammar::new(states, &[4], 1)?;
        assert_eq!(choices(&short), [2]);
        assert_eq!(choices(&long), [0, 2]);
        long.advance(0);
        assert_eq!(choices(&long), [1, 2]);
        long.advance(1);
        assert_eq!(long.states[long.current].minimum, 0);
        assert!(Grammar::new(Grammar::compile("bba", &tokens)?, &[4], 2).is_err());
        assert!(Grammar::new(Grammar::compile("c", &tokens)?, &[4], 4).is_err());
        assert!(validate("a)|(?:b").is_err());
        Ok(())
    }

    #[test]
    fn split_unicode_and_stop_tokens() -> Result<()> {
        let tokens = vec![(0, vec![0xe4]), (1, vec![0xb8, 0xad]), (2, vec![b'1'])];
        let states = Grammar::compile("中[0-9]?", &tokens)?;
        let vocabulary = Vocabulary {
            tokens: OnceCell::from(tokens),
            compiled: None,
        };
        let mut output = String::new();
        let mut grammar = Grammar::new(states, &[3, 4], 4)?;
        for id in [0, 1] {
            assert_eq!(choices(&grammar), [id]);
            grammar.advance(id as u32);
            grammar.append(&vocabulary, id as u32, &mut output);
        }
        assert_eq!(output, "中");
        assert_eq!(choices(&grammar), [2, 3, 4]);
        grammar.advance(2);
        assert_eq!(choices(&grammar), [3, 4]);
        Ok(())
    }
}
