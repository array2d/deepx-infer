mod nccl;
#[cfg(test)]
mod verification;

use super::{Engine, Prompt, Readback};
use anyhow::{Result, ensure};
use nccl::Channel;
use sha2::{Digest, Sha256};
use std::{
    collections::{BTreeMap, BTreeSet},
    fs,
    io::{Read, Write},
    net::{Shutdown, TcpStream},
    path::PathBuf,
    time::{Duration, Instant},
};

struct Region {
    device: i32,
    address: *mut u8,
    bytes: usize,
}

pub struct Measurement {
    pub bytes: usize,
    pub regions: usize,
    pub devices: usize,
    pub transfer: Duration,
}

pub struct Connection {
    control: TcpStream,
    model: [u8; 32],
    deadline: Duration,
    log: PathBuf,
    inspected: usize,
    channels: BTreeMap<i32, Channel>,
    rank: i32,
    sequence: u64,
}

fn agree(control: &mut TcpStream, expected: &[u8]) -> Result<()> {
    control.write_all(expected)?;
    let mut peer = vec![0; expected.len()];
    control.read_exact(&mut peer)?;
    ensure!(peer == expected, "incompatible handoff");
    Ok(())
}

fn require_direct(log: &str) -> Result<()> {
    let mut send = 0;
    let mut receive = 0;
    for line in log.lines().filter(|line| {
        line.contains(" via ") && (line.contains("Channel ") || line.contains(" via NET/"))
    }) {
        ensure!(
            line.split_once(" via NET/IB/")
                .and_then(|(_, path)| path.split('/').nth(1))
                == Some("GDRDMA"),
            "indirect NCCL channel"
        );
        send += usize::from(line.contains("[send]"));
        receive += usize::from(line.contains("[receive]"));
    }
    ensure!(
        send > 0 && send == receive,
        "missing bidirectional GPU Direct proof"
    );
    Ok(())
}

impl Connection {
    pub fn open(
        mut control: TcpStream,
        model: [u8; 32],
        prefill: bool,
        deadline: Duration,
    ) -> Result<Self> {
        for (key, expected) in [
            ("NCCL_NET", "IB"),
            ("NCCL_PROTO", "Simple"),
            ("NCCL_ALGO", "Ring"),
            ("NCCL_RUNTIME_CONNECT", "0"),
            ("NCCL_NET_GDR_READ", "1"),
            ("NCCL_DEBUG", "INFO"),
        ] {
            ensure!(std::env::var(key)? == expected, "{key} must be {expected}");
        }
        let log = PathBuf::from(std::env::var("NCCL_DEBUG_FILE")?);
        ensure!(
            log.is_absolute() && !log.try_exists()?,
            "expected a fresh NCCL log"
        );
        control.set_nodelay(true)?;
        control.set_read_timeout(Some(deadline))?;
        control.set_write_timeout(Some(deadline))?;
        let rank = i32::from(!prefill);
        control.write_all(&[rank as u8])?;
        let mut peer = [0];
        control.read_exact(&mut peer)?;
        ensure!(i32::from(peer[0]) == 1 - rank, "invalid handoff pair");
        agree(&mut control, &model)?;
        Ok(Self {
            control,
            model,
            deadline,
            log,
            inspected: 0,
            channels: BTreeMap::new(),
            rank,
            sequence: 0,
        })
    }

    fn identity(&self, request: u64, prompt: &Prompt) -> Sha256 {
        let mut digest = Sha256::new();
        digest.update(self.model);
        digest.update(self.sequence.to_le_bytes());
        digest.update(request.to_le_bytes());
        digest.update(prompt.configuration.maximum_new_tokens.to_le_bytes());
        digest.update(prompt.prompt_tokens.to_le_bytes());
        digest.update(bytemuck::cast_slice::<u32, u8>(&prompt.history));
        digest
    }

    fn transfer(&mut self, mut digest: Sha256, regions: &[Region]) -> Result<Measurement> {
        let _scope = Readback::RejectInference.enter();
        let mut devices = BTreeSet::new();
        for region in regions {
            digest.update(region.device.to_le_bytes());
            digest.update(region.bytes.to_le_bytes());
            devices.insert(region.device);
        }
        agree(&mut self.control, &digest.finalize())?;
        for &device in &devices {
            if let std::collections::btree_map::Entry::Vacant(slot) = self.channels.entry(device) {
                let channel = Channel::connect(device, self.rank, &mut self.control)?;
                let log = fs::read_to_string(&self.log)?;
                require_direct(&log[self.inspected..])?;
                self.inspected = log.len();
                agree(&mut self.control, b"direct")?;
                slot.insert(channel);
            }
        }
        let start = Instant::now();
        for &device in &devices {
            self.channels
                .get_mut(&device)
                .unwrap()
                .transfer(regions, start + self.deadline)?;
        }
        agree(&mut self.control, b"complete")?;
        self.sequence += 1;
        Ok(Measurement {
            bytes: regions.iter().map(|region| region.bytes).sum(),
            devices: devices.len(),
            regions: regions.len(),
            transfer: start.elapsed(),
        })
    }

    fn disconnect(&mut self) {
        let _ = self.control.shutdown(Shutdown::Both);
        self.channels.clear();
    }

    pub fn send(
        &mut self,
        request: u64,
        engine: &mut Engine,
        prompt: Prompt,
    ) -> Result<(Duration, Measurement)> {
        ensure!(self.rank == 0, "expected prefill role");
        let digest = self.identity(request, &prompt);
        let started = Instant::now();
        let source = engine
            .prefill_for_decode(prompt)
            .inspect_err(|_| self.disconnect())?;
        let prefill = started.elapsed();
        let mut regions = Vec::new();
        source
            .send_indexed(|device, address, bytes| {
                regions.push(Region {
                    device,
                    address: address.cast_mut(),
                    bytes,
                });
                Ok(())
            })
            .inspect_err(|_| self.disconnect())?;
        let measurement = self
            .transfer(digest, &regions)
            .inspect_err(|_| self.disconnect())?;
        Ok((prefill, measurement))
    }

    pub fn receive(&mut self, request: u64, prompt: Prompt) -> Result<(Prompt, Measurement)> {
        ensure!(self.rank == 1, "expected decode role");
        let digest = self.identity(request, &prompt);
        let mut regions = Vec::new();
        let prompt = prompt
            .receive_prefill(|device, address, bytes| {
                regions.push(Region {
                    device,
                    address,
                    bytes,
                });
                Ok(())
            })
            .inspect_err(|_| self.disconnect())?;
        let measurement = self
            .transfer(digest, &regions)
            .inspect_err(|_| self.disconnect())?;
        Ok((prompt, measurement))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::net::TcpListener;

    #[test]
    fn require_all_channels_direct() {
        let valid = "[send] via NET/IB/0/GDRDMA\n[receive] via NET/IB/0/GDRDMA";
        assert!(require_direct(valid).is_ok());
        for log in [
            "",
            "[send] via NET/IB/0/GDRDMA",
            "[receive] via NET/IB/0",
            "[send] via NET/Socket/0",
        ] {
            assert!(require_direct(log).is_err());
        }
        assert!(require_direct(&format!("{valid}\n[send] via NET/IB/0")).is_err());
    }

    #[test]
    fn control_rejects_mismatched_requests_and_peer_exit() -> Result<()> {
        let listener = TcpListener::bind("127.0.0.1:0")?;
        let mut sender = TcpStream::connect(listener.local_addr()?)?;
        let (mut receiver, _) = listener.accept()?;
        let peer = std::thread::spawn(move || {
            agree(&mut receiver, b"same").unwrap();
            assert!(agree(&mut receiver, b"left").is_err());
        });
        agree(&mut sender, b"same")?;
        assert!(agree(&mut sender, b"peer").is_err());
        peer.join().unwrap();
        assert!(agree(&mut sender, b"lost").is_err());
        Ok(())
    }
}
