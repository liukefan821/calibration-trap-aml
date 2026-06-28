//! onchain-ingest — fetch Ethereum transactions for a set of seed addresses and
//! write an edge list (from,to,value,timestamp,hash) to CSV for graph construction.
//!
//! Why Rust here: at scale you ingest millions of transfers and run k-hop neighbour
//! expansion; Rust keeps this fast and memory-tight. The Python side (PyG) consumes
//! the emitted CSV, so the two halves stay decoupled — no FFI, no maturin friction.
//!
//! Step-1 transport: the Etherscan API (per-address tx history). When you move to
//! full-node ingestion later, use `alloy` (ethers-rs is deprecated).
//!
//! Build & run:
//!   cd rust-ingest
//!   cargo run --release -- --seeds ../seeds.txt --hops 1 --out ../data/eth/edges.csv

use std::collections::HashSet;
use std::path::PathBuf;
use std::time::Duration;

use anyhow::{Context, Result};
use clap::Parser;
use serde::Deserialize;

/// Etherscan V2 unified endpoint (chainid selects the chain; 1 = Ethereum mainnet).
/// NOTE: if calls fail, verify the current base URL / params at https://docs.etherscan.io/
const ETHERSCAN_BASE: &str = "https://api.etherscan.io/v2/api";

#[derive(Parser, Debug)]
#[command(about = "Fetch ETH txs for seed addresses and emit a graph edge list (CSV).")]
struct Args {
    /// Comma-separated seed addresses, OR a path to a file with one address per line.
    #[arg(long)]
    seeds: String,

    /// k-hop neighbour expansion depth (1 = only the seeds' direct transactions).
    #[arg(long, default_value_t = 1)]
    hops: usize,

    /// Max new addresses to expand per hop (guards against graph explosion).
    #[arg(long, default_value_t = 200)]
    max_per_hop: usize,

    /// Max transactions to pull per address (Etherscan page size).
    #[arg(long, default_value_t = 2000)]
    offset: usize,

    /// Output CSV path.
    #[arg(long, default_value = "data/eth/edges.csv")]
    out: PathBuf,

    /// EVM chain id (1 = Ethereum mainnet).
    #[arg(long, default_value_t = 1)]
    chainid: u64,
}

#[derive(Debug, Deserialize)]
struct EtherscanResp {
    status: String,
    message: String,
    result: serde_json::Value,
}

#[derive(Debug, Deserialize, Clone)]
struct Tx {
    hash: String,
    #[serde(rename = "timeStamp")]
    time_stamp: String,
    from: String,
    #[serde(default)]
    to: String,
    value: String,
}

async fn fetch_txlist(
    client: &reqwest::Client,
    api_key: &str,
    chainid: u64,
    offset: usize,
    address: &str,
) -> Result<Vec<Tx>> {
    let url = format!(
        "{ETHERSCAN_BASE}?chainid={chainid}&module=account&action=txlist\
&address={address}&startblock=0&endblock=99999999&page=1&offset={offset}&sort=asc&apikey={api_key}"
    );

    let resp: EtherscanResp = client
        .get(&url)
        .send()
        .await
        .context("etherscan request failed")?
        .json()
        .await
        .context("etherscan json decode failed")?;

    if resp.status != "1" {
        // "0" + "No transactions found" is normal for fresh addresses; surface anything else.
        if !resp.message.to_lowercase().contains("no transactions") {
            eprintln!("  ! {address}: {} (status={})", resp.message, resp.status);
        }
        return Ok(vec![]);
    }

    Ok(serde_json::from_value(resp.result).unwrap_or_default())
}

fn load_seeds(seeds: &str) -> Result<Vec<String>> {
    let is_addr = |s: &str| s.starts_with("0x") && s.len() == 42;
    let path = std::path::Path::new(seeds);
    if path.exists() {
        let content = std::fs::read_to_string(path)?;
        Ok(content
            .lines()
            .map(|l| l.trim().to_lowercase())
            .filter(|l| is_addr(l))
            .collect())
    } else {
        Ok(seeds
            .split(',')
            .map(|s| s.trim().to_lowercase())
            .filter(|s| is_addr(s))
            .collect())
    }
}

#[tokio::main]
async fn main() -> Result<()> {
    dotenvy::dotenv().ok();
    let api_key = std::env::var("ETHERSCAN_API_KEY")
        .context("set ETHERSCAN_API_KEY in your .env (grab a free key at etherscan.io)")?;

    let args = Args::parse();
    let client = reqwest::Client::builder()
        .timeout(Duration::from_secs(30))
        .build()?;

    let mut frontier = load_seeds(&args.seeds)?;
    let mut visited: HashSet<String> = HashSet::new();
    let mut edges: Vec<Tx> = Vec::new();

    if frontier.is_empty() {
        anyhow::bail!("no valid 0x... addresses parsed from --seeds");
    }
    println!("[*] seeds: {} | hops: {}", frontier.len(), args.hops);

    for hop in 0..args.hops {
        println!("--- hop {hop} | frontier size {} ---", frontier.len());
        let mut next_frontier: HashSet<String> = HashSet::new();

        for (i, addr) in frontier.iter().enumerate() {
            if !visited.insert(addr.clone()) {
                continue; // already processed
            }

            let txs = fetch_txlist(&client, &api_key, args.chainid, args.offset, addr).await?;
            println!("  [{}/{}] {addr}: {} txs", i + 1, frontier.len(), txs.len());

            for tx in &txs {
                next_frontier.insert(tx.from.to_lowercase());
                if !tx.to.is_empty() {
                    next_frontier.insert(tx.to.to_lowercase());
                }
                edges.push(tx.clone());
            }

            // Etherscan free tier ~5 req/s — stay comfortably under it.
            tokio::time::sleep(Duration::from_millis(250)).await;
        }

        frontier = next_frontier
            .into_iter()
            .filter(|a| !visited.contains(a))
            .take(args.max_per_hop)
            .collect();
        if frontier.is_empty() {
            break;
        }
    }

    if let Some(parent) = args.out.parent() {
        std::fs::create_dir_all(parent)?;
    }
    let mut wtr = csv::Writer::from_path(&args.out)?;
    wtr.write_record(["from", "to", "value", "timestamp", "hash"])?;
    for tx in &edges {
        wtr.write_record([&tx.from, &tx.to, &tx.value, &tx.time_stamp, &tx.hash])?;
    }
    wtr.flush()?;

    println!(
        "\n[\u{2713}] wrote {} edges across {} addresses -> {}",
        edges.len(),
        visited.len(),
        args.out.display()
    );
    Ok(())
}
