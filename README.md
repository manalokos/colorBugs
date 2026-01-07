# WebGPU Agents Prototype

Minimal WebGPU starter: 1024×1024 “world”, a flat agent buffer, and a compute step that updates position from velocity.

## Run

Because WebGPU + module scripts require a web server (not `file://`), run a local server.

### Option A: Python

```bash
python -m http.server 8000
```

Open:

- http://localhost:8000/

### Option B: Node

```bash
npx serve .
```

## Notes

- Agent buffer layout (storage buffer): 4 floats/agent: `x, y, vx, vy`
- Canvas is exactly 1024×1024 pixels.
- Render is `point-list` (1 pixel per agent).

If you want `agentCount` not divisible by 256, we’ll add a tiny count/params buffer for bounds checks.
