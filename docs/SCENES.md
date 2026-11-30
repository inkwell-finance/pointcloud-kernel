# Scenes

Runnable scene files live in `scenes/`. Every scene uses only `proc:` assets or files under
`assets/`, so each runs from a clean checkout:

```
cargo run --release -p pck-cli -- render scenes/<name>.toml --out <name>.png --steps N --dt DT
cargo run --release -p pck-cli -- view scenes/<name>.toml
```

`--steps N --dt DT` advances every object clock by `N * DT` seconds before the frame is
rendered (`pck render --help` lists the sequence options).

## `interactive`

Shows: three objects (`left` a mesh cube morphing into an octahedron, `middle` an animated torus,
`right` a sphere morphing into the cube) responding to key signals (`key_3`, `key_4`, `key_f1`)
and click signals (`click_left`, `click_right`).

```
cargo run --release -p pck-cli -- view scenes/interactive.toml
```

## `showcase`

Shows: seven objects with seven scripts, opaque and additive in one frame: a spinning torus
that morphs into an octahedron (two parallel timeline branches), a rolling additive torus with a
per-sample colour pulse, an orbiting sphere on eased position tweens, an additive octahedron
that raises the signal `beat` every 1.5 s, a cube that awaits `beat` and pops its scale, an
object that awaits the asynchronous load of a file asset (`load "scan"`, a file under
`assets/`) while all others keep animating and then morphs into and back from it, and a
sphere dust cloud on a slow clock (`speed = 0.4`).

```
cargo run --release -p pck-cli -- render scenes/showcase.toml --out showcase.png --steps 240 --dt 0.01666667
cargo run --release -p pck-cli -- view scenes/showcase.toml
```

It exercises the script language (parallel branches, tweens and easings,
signals and awaits, asset loads, clocks) and mixed blend modes. The fixture behind `scan` is
tiny, so the await lasts a few steps; the asynchronous 2M-triangle case is workload L of
`docs/RUBRIC.md` (`pck bench`).
