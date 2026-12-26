# USB devices (`[usb]`)

Hands chosen USB devices to the agent's sandboxed commands (`run_argv`):
an ESP32 HID/CDC gadget, a capture dongle, a programmer. Off by default.
For a UART console prefer `[serial]` (`docs/serial.md`) — it keeps the port
open between turns and has expect/arm.

**What you are granting:** sandboxed commands may open every `/dev` node the
device exposes (hidraw, tty, video, `/dev/bus/usb/BBB/DDD` = full libusb
control incl. reset). Two kinds are held back:

- `/dev/input/*` (evdev, mouse, joystick: every key and click) — bound only
  with `input: true` on the device.
- Block nodes (USB storage) — never. Raw disks stay denied.

Do not share a keyboard you type on, with or without `input: true`: its hidraw,
hiddev and libusb nodes carry the same keystrokes, and those are bound. They
cannot be held back in general, a HID gadget is used through exactly them.

## How it works

- A device is declared by `id` (`vvvv:pppp`, as `lsusb` prints) and optional
  `serial`. Bus/device numbers change on replug, so nothing keys on them.
- Before each sandboxed command the matching devices are looked up in sysfs
  and their current nodes `--dev-bind`-ed into bwrap. Replug needs nothing.
- The system prompt names each device and its current nodes. No `/sys` inside
  the sandbox: open the `/dev` path directly (libusb/hidapi enumeration may
  not find the device).
- Unix permissions still apply — the agent runs as you. Default udev modes
  (hidraw `0600 root`) need a rule.
- User config layer only; a project layer may only set `enabled: false`.
- Firejail backend: not bound (bwrap only).

## Setup — HTTP UI

Left drawer → **usb — devices** → `share…` on the device. The panel shows:

1. the YAML to paste into `~/.config/agent/agent.<host>.yaml` (devices are
   per machine),
2. a udev rule (without `input` unless the device has `input: true`;
   `/etc/udev/rules.d/70-agent-<name>.rules`, `MODE 0660`, your
   group, `uaccess`) + the `udevadm` reload command,
3. **reload [usb] from config** — re-reads `[usb]` only, no restart.

Per-node ✓/✗ shows whether you can open it now.

## Config

```yaml
usb:
  enabled: true
  devices:
    - name: knob                 # what the model calls it
      id: "303a:4001"
      serial: "44095c21641c"     # optional: this unit only
      description: "ESP32-S3 radial knob, HID input reports on hidraw"
      # input: true              # also its /dev/input nodes; off by default
      # enabled: false           # keep the entry, stop sharing
```
