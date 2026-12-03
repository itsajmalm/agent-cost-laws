# agent-cost-laws

How the cost of LLM agents grows with episode length, tested on 2,628 public agent trajectories.

Code for Sect. 5 of *From Generation to Agency* (chapter submitted to Springer SCI).

## Run

```bash
pip install -r requirements.txt
python run.py
```

Results go to `results/`. The first run downloads about 3.5 GB.

## Layout

```
run.py        one command, four steps
agentcost/    extract · analyze · escalate · figures
data/         the 49 HAL runs used
results/      outputs behind every number in the paper
docs/         full details
```

Details: [docs/DETAILS.md](docs/DETAILS.md)
