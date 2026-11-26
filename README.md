# TAO Performance Network (TPN)

TPN is a Bittensor subnet that incentivizes miners to build high-performance, quantized language models. Each competition is a continuous king of the hill: miners benchmark their own GGUF models and submit the model plus the benchmark run ids to the leader validator, signed by their hotkey. The leader verifies each run really benchmarked the submitted model, and a submission that passes the competition's gates and beats the current king by the required margin takes the hill, and with it the competition's whole emission share. Each new king's model is copied into the TPN HuggingFace org and published after a short private window.

## Docs

- [Subnet Overview (miner perspective)](docs/Overview.md)
- [Running a Validator](docs/Validator.md)
- [Miner Operations](docs/Miner.md)
- [Contributor Guide](docs/Contributor.md)
