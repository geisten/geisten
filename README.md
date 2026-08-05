# geisten 👻

**Local AI that belongs to you.** A tiny, dependency-free CPU inference engine
and the agents, assistants, and appliances built on it — private, offline, on
hardware you already own, down to a Raspberry Pi. No GPU, no cloud, no Python at
runtime.

## The stack

`geistlib` is the engine; everything else links it in-process. One small C
library at the bottom, real applications on top.

```
        geist-wissen   geistshell   geist-home-assistant   geistagent
             └──────────────┴─────────────┴──────────────────┘
                              geistlib  (engine)
```

## Projects

| Project | Role | What it is |
|---|---|---|
| [geistlib](https://github.com/geisten/geistlib) | engine | Dependency-free C23 inference engine for small LLMs — ternary BitNet, CPU-first, runs on a Raspberry Pi |
| [geistshell](https://github.com/geisten/geistshell) | agent | Governed, auditable agent that learns from real runs — policy-gated and budget-bounded in C23; grammar-constrained decoding gets valid actions out of small models never trained for the format |
| [geist-wissen](https://github.com/geisten/geist-wissen) | assistant | Local knowledge assistant, links geistlib in-process — offline, CPU-only, no GPU/cloud/Python |
| [homebrew-tap](https://github.com/geisten/homebrew-tap) | install | `brew tap geisten/tap` — packages for macOS and Linux |

**Also in the works (private):** **geistagent** — model-adaptive agent runtime
whose capability profiles give tool-calling to models that were never trained
for it; **geist-home-assistant** — a local conversation appliance for Home
Assistant, running entirely on the box.

## More

🌐 [geisten.net](https://www.geisten.net)
