# Security and Safety Guidance

## Repository hygiene

- Keep robot addresses in local environment variables, never in committed code or docs.
- Do not commit passwords, tokens, keys, cookies, recordings, model caches, checkpoints, or virtual environments.
- Use `.env.example` only as a placeholder reference; real values belong in ignored local configuration.

## API exposure

- Bind `GESTURE_API_HOST` to `127.0.0.1` when Command Center runs on the same machine.
- If remote access is required, place the API behind authentication, TLS, network restrictions, and rate limiting.
- Apply authentication and authorization again at the robot-side command bridge.

## Motion safety

- Validate with `--dry-run` first.
- Confirm camera orientation and left/right mappings before movement.
- Require stable detections and preserve command cooldowns.
- Keep an independent hardware or robot-native E-stop available.
- Treat loss of camera, inference, API, or network connectivity as a stop condition.
