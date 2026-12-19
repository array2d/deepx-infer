use super::experts::{ACTIVE, Experts, Route, WIDTH};
use crate::storage::Store;
use anyhow::{Result, ensure};
use serde::{Deserialize, Serialize};
use std::io::{self, BufRead, Write};

const ENTRY: &str = "/model/deepseek/program/experts/route";
const COMPUTE: &str = "/model/deepseek/program/experts/compute";

#[derive(Serialize, Deserialize)]
#[serde(rename_all = "snake_case")]
enum Instruction {
    Route { next: String },
    Compute,
}

pub fn publish(store: &mut Store) -> Result<()> {
    store.write(
        ENTRY,
        &serde_json::to_vec(&Instruction::Route {
            next: COMPUTE.into(),
        })?,
    )?;
    store.write(COMPUTE, &serde_json::to_vec(&Instruction::Compute)?)
}

#[derive(Deserialize)]
struct Request {
    layer: usize,
    input: Vec<f32>,
}

fn execute(
    store: &mut Store,
    experts: &mut Experts,
    frame: &str,
    request: Request,
) -> Result<serde_json::Value> {
    ensure!(
        request.input.len() == WIDTH,
        "expert frame expects one position"
    );
    let counter = format!("{frame}/instruction");
    let routes = format!("{frame}/routes");
    let input = format!("{frame}/input");
    let layer = format!("{frame}/layer");
    let guard = store.lock("expert-frames")?;
    store.write(&input, bytemuck::cast_slice(&request.input))?;
    store.write(&layer, &request.layer.to_ne_bytes())?;
    store.write(&counter, ENTRY.as_bytes())?;
    drop(guard);
    let values = experts.upload_input(
        bytemuck::try_cast_slice(store.read(&input)?)
            .map_err(|_| anyhow::anyhow!("invalid hidden state"))?,
    )?;
    loop {
        let path = std::str::from_utf8(store.read(&counter)?)?.to_owned();
        let instruction: Instruction = serde_json::from_slice(store.read(&path)?)?;
        let number = usize::from_ne_bytes(store.read(&layer)?.try_into()?);
        match instruction {
            Instruction::Route { next } => {
                ensure!(next == COMPUTE, "invalid routing target");
                experts.select_device(number, &values, 1)?;
                let selected = experts.selected(1)?;
                let _guard = store.lock("expert-frames")?;
                store.write(&routes, &serde_json::to_vec(&selected)?)?;
                store.write(&counter, next.as_bytes())?;
            }
            Instruction::Compute => {
                let selected: [Route; ACTIVE] = serde_json::from_slice(store.read(&routes)?)?;
                let output = experts.forward(number, &values, 1)?;
                let _guard = store.lock("expert-frames")?;
                store.write(&format!("{frame}/output"), bytemuck::cast_slice(&output))?;
                store.write(&counter, b"return")?;
                return Ok(
                    serde_json::json!({"layer": number,"routes": selected,"output": output}),
                );
            }
        }
    }
}

pub fn snapshot(store: &mut Store, frame: &str) -> Result<serde_json::Value> {
    ensure!(
        frame.starts_with("/execution/") && frame.ends_with("/frames/0"),
        "expected an execution frame"
    );
    let _guard = store.lock("expert-frames")?;
    let instruction = std::str::from_utf8(store.read(&format!("{frame}/instruction"))?)?.to_owned();
    let mut state = serde_json::json!({"instruction":instruction});
    if instruction != "waiting" {
        state["layer"] =
            usize::from_ne_bytes(store.read(&format!("{frame}/layer"))?.try_into()?).into();
        state["input_elements"] = (store.read(&format!("{frame}/input"))?.len() / 4).into();
    }
    if matches!(instruction.as_str(), COMPUTE | "return") {
        let routes: [Route; ACTIVE] =
            serde_json::from_slice(store.read(&format!("{frame}/routes"))?)?;
        state["routes"] = serde_json::to_value(routes)?;
    }
    if instruction == "return" {
        state["output_elements"] = (store.read(&format!("{frame}/output"))?.len() / 4).into();
    }
    Ok(state)
}

pub fn run(store: &mut Store, layer: Option<usize>) -> Result<()> {
    let mut experts = Experts::load(store, layer)?;
    let frame = format!("/execution/{:016x}/frames/0", rand::random::<u64>());
    store.write(&format!("{frame}/instruction"), b"waiting")?;
    let mut ready = experts.report();
    ready["frame"] = frame.clone().into();
    println!("{ready}");
    io::stdout().flush()?;
    let result = io::stdin()
        .lock()
        .lines()
        .try_for_each(|line| -> Result<()> {
            let request = serde_json::from_str(&line?)?;
            let output = execute(store, &mut experts, &frame, request)?;
            println!("{output}");
            Ok(io::stdout().flush()?)
        });
    let _guard = store.lock("expert-frames")?;
    store.delete_tree(&format!("{frame}/"))?;
    result
}
