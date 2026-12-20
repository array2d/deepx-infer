use super::experts::{ACTIVE, Experts, Route, WIDTH};
use crate::storage::Store;
use anyhow::{Result, ensure};
use serde::Deserialize;
use std::io::{self, BufRead, Write};

const ENTRY: &str = "/model/deepseek/program/experts/route";
const COMPUTE: &str = "/model/deepseek/program/experts/compute";

pub fn publish(store: &mut Store) -> Result<()> {
    store.put_text(ENTRY, "route")?;
    store.put_text(&format!("{ENTRY}/next"), COMPUTE)?;
    store.put_text(COMPUTE, "compute")
}

fn read_routes(store: &mut Store, path: &str) -> Result<[Route; ACTIVE]> {
    let experts: [u32; ACTIVE] = store.array(&format!("{path}/experts"))?.try_into()?;
    let coefficients: &[f32; ACTIVE] = store.array(&format!("{path}/coefficients"))?.try_into()?;
    Ok(std::array::from_fn(|index| Route {
        expert: experts[index] as usize,
        coefficient: coefficients[index],
    }))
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
    store.put_slice(&input, &request.input)?;
    store.put(&layer, request.layer)?;
    store.put_text(&counter, ENTRY)?;
    drop(guard);
    experts.upload_input(
        bytemuck::try_cast_slice(store.read(&input)?)
            .map_err(|_| anyhow::anyhow!("invalid hidden state"))?,
    )?;
    loop {
        let path = std::str::from_utf8(store.read(&counter)?)?.to_owned();
        let number = store.scalar::<usize>(&layer)?;
        match store.text(&path)? {
            "route" => {
                let next = store.text(&format!("{path}/next"))?.to_owned();
                ensure!(next == COMPUTE, "invalid routing target");
                experts.select_device(number, 1)?;
                let selected = experts.selected(1)?;
                let _guard = store.lock("expert-frames")?;
                let selected: &[Route; ACTIVE] = selected.as_slice().try_into()?;
                store.put_slice(
                    &format!("{routes}/experts"),
                    &selected.each_ref().map(|route| route.expert as u32),
                )?;
                store.put_slice(
                    &format!("{routes}/coefficients"),
                    &selected.each_ref().map(|route| route.coefficient),
                )?;
                store.put_text(&counter, &next)?;
            }
            "compute" => {
                let selected = read_routes(store, &routes)?;
                let output = experts.forward(number, 1)?;
                let _guard = store.lock("expert-frames")?;
                store.put_slice(&format!("{frame}/output"), &output)?;
                store.put_text(&counter, "return")?;
                return Ok(
                    serde_json::json!({"layer": number,"routes": selected,"output": output}),
                );
            }
            _ => anyhow::bail!("invalid expert instruction"),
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
        state["layer"] = store.scalar::<usize>(&format!("{frame}/layer"))?.into();
        state["input_elements"] = (store.read(&format!("{frame}/input"))?.len() / 4).into();
    }
    if matches!(instruction.as_str(), COMPUTE | "return") {
        let routes = read_routes(store, &format!("{frame}/routes"))?;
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
    store.put_text(&format!("{frame}/instruction"), "waiting")?;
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
