---
title: Redrob Skeptical Ranker Sandbox
sdk: gradio
sdk_version: 5.50.0
app_file: app.py
pinned: false
license: mit
---

# Redrob Rubric-Driven Skeptical Ranker -- Sandbox

A hosted, runnable demo of the RDSR candidate ranker for a Senior AI Engineer role. It runs the
exact pipeline used at scale on a small candidate sample, end to end, on CPU.

## What you can do here

- Run the ranker on the bundled demo (the challenge's official candidate sample plus a few
  clearly-synthetic impossible profiles), or upload your own `.json` / `.jsonl` of up to 100
  candidates.
- See the ranked output and download it as a CSV in the required submission format.
- Watch the consistency / honeypot gate reject the planted traps, with the reason for each.
- Open any ranked candidate and read the five-layer score breakdown that produced its rank.

## How it works

The ranker insists a candidate demonstrate fit rather than claim it, through a five-layer
cascade: a consistency / honeypot gate, evidence fit (best-role match against the rubric),
coherence (self-description versus actual career), anti-signals (the job description's explicit
disqualifiers), and availability. The final score is the product of the last four layers.

This Space calls the same `precompute()` and `rank_from_features()` functions the command-line
pipeline uses, so the behaviour you see here is the behaviour that runs on the full pool.

## Relationship to the spec

Per the submission spec, a sandbox must accept a small candidate sample, run the system end to
end into a ranked CSV, and finish within the compute budget on CPU. This demo does all three;
on the bundled sample it completes in well under a minute.

Full source, methodology, and evaluation: https://github.com/Ayushpani/india_runs_hackathon
