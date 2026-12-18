use crate::inference::configuration::Configuration;
use anyhow::{Result, ensure};
use serde::Deserialize;

#[derive(Deserialize)]
pub struct Message {
    role: String,
    content: String,
}

#[derive(Clone, Copy, serde::Serialize, Deserialize)]
pub enum Template {
    DeepSeekReasoning,
    DenseQwen,
    Qwen4,
}

impl Template {
    pub fn render(&self, messages: &[Message], configuration: &Configuration) -> Result<String> {
        ensure!(!messages.is_empty(), "missing messages");
        if matches!(self, Self::DeepSeekReasoning) {
            let mut prompt = String::from("<｜begin▁of▁sentence｜>");
            prompt.push_str(&configuration.system_prompt);
            for message in messages {
                ensure!(!message.content.contains("<｜"), "reserved chat delimiter");
                match message.role.as_str() {
                    "system" => prompt.push_str(&message.content),
                    "user" => prompt.push_str(&format!("<｜User｜>{}", message.content)),
                    "assistant" => prompt.push_str(&format!(
                        "<｜Assistant｜>{}<｜end▁of▁sentence｜>",
                        message.content
                    )),
                    _ => anyhow::bail!("unsupported role"),
                }
            }
            prompt.push_str("<｜Assistant｜>");
            prompt.push_str(&configuration.assistant_prefix);
            return Ok(prompt);
        }
        let system = match self {
            Self::DenseQwen if messages[0].role == "system" => "",
            _ => &configuration.system_prompt,
        };
        let assistant = &configuration.assistant_prefix;
        let mut prompt = String::new();
        if !system.is_empty() {
            prompt.push_str(&format!("<|im_start|>system\n{system}<|im_end|>\n"));
        }
        for message in messages {
            ensure!(
                matches!(message.role.as_str(), "user" | "assistant" | "system"),
                "unsupported role"
            );
            ensure!(
                !message.content.contains("<|im_start|>")
                    && !message.content.contains("<|im_end|>"),
                "reserved chat delimiter"
            );
            prompt.push_str(&format!("<|im_start|>{}\n", message.role));
            if message.role == "assistant" {
                prompt.push_str(assistant);
            }
            prompt.push_str(&message.content);
            prompt.push_str("<|im_end|>\n");
        }
        prompt.push_str("<|im_start|>assistant\n");

        prompt.push_str(assistant);
        Ok(prompt)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn explicit_system_and_assistant_delimiters() -> Result<()> {
        let messages: Vec<Message> = serde_json::from_str(
            r#"[{"role":"system","content":"Answer briefly."},{"role":"assistant","content":"OK"}]"#,
        )?;
        let dense = Template::DenseQwen.render(&messages, &Configuration::default())?;
        assert_eq!(
            dense,
            "<|im_start|>system\nAnswer briefly.<|im_end|>\n<|im_start|>assistant\nOK<|im_end|>\n<|im_start|>assistant\n"
        );
        let hybrid = Template::Qwen4.render(
            &messages,
            &Configuration {
                system_prompt: "Reasoning effort is set to off.".into(),
                assistant_prefix: "<think></think>".into(),
                ..Configuration::default()
            },
        )?;
        assert!(hybrid.starts_with("<|im_start|>system\nReasoning effort is set to off."));
        assert_eq!(hybrid.matches("<think></think>").count(), 2);
        Ok(())
    }
}
