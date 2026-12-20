# Paraglide

> **Alpha Software** — Active development; Windows 11/10 first. Linux (AT-SPI) and macOS (AX API) backends are planned via the abstract `AccessibilityBackend` interface.

**Paraglide** is a free, open-source, voice-controlled computer-use agent for Windows that operates your desktop through **OS UI Automation (UIA)** instead of screenshots.

## Demo

<!-- TODO: Add recorded GIF / video demo -->
*Demo video / GIF coming soon.*

## Why Paraglide?
- **No screenshots**: Reads native accessibility trees (fast, low bandwidth, privacy-preserving).
- **Local-first 3-tier pipeline**:
  1. **Tier 1 (System Intents, offline)**: Brightness, volume, media, Wi-Fi/Bluetooth (WinRT Radio API + UI fallback), time/date, battery, editing & navigation shortcuts.
  2. **Tier 2 (UI Fast Path, offline)**: Fuzzy element matching across foreground windows, popups, and shell surfaces (`click`, `right-click`, `type`, `press`, `scroll`, `open`, `switch to`).
  3. **Tier 3 (Strict AI Gate, optional)**: Multi-step plans, freeform edits, and summarization via Groq (`openai/gpt-oss-20b` primary) or Gemini (`gemini-2.5-flash` fallback).
- **Non-activating overlay**: Stays on top without stealing focus from your active app; drag any edge/corner to resize.

## Installation

1. **Prerequisites**: Python 3.11+ on Windows 10/11.
2. **Clone & install**:
   ```powershell
   git clone https://github.com/<your-username>/paraglide.git
   cd paraglide
   python -m venv .venv
   .venv\Scripts\Activate.ps1
   pip install -r requirements.txt
   ```
3. **Run Paraglide**:
   ```powershell
   python -m paraglide
   ```
   On first launch, the Setup Wizard guides you through microphone check, voice mode (Groq Whisper or offline `faster-whisper`), optional API keys (stored in Windows Credential Manager), and privacy acknowledgement.

   For CLI debugging:
   ```powershell
   python -m paraglide --cli
   ```

## Usage
- **Hold-to-talk**: Hold **Right Ctrl** (customizable in **Tray → Settings**), speak a command, and release.
- **Typed fallback**: Press `Ctrl+Shift+Space` to type a command without stealing focus permanently.
- **Panic stop (Kill Switch)**: Press `Ctrl+Shift+F12` anytime to abort immediately.

### Example Voice Commands
- *"Turn brightness to 50"*, *"Minimum brightness"*, *"Volume to 30"*, *"Mute"*
- *"Turn on Bluetooth"*, *"Turn off Wi-Fi"*, *"What time is it?"*, *"Battery level"*
- *"Open Chrome"*, *"Open a new tab"*, *"Close this tab"*, *"Scroll down"*, *"Scroll to bottom"*
- *"Copy"*, *"Paste"*, *"Undo"*, *"Select all"*, *"Click Save"*
- *"Open a new tab and search for Gmail"*, *"Summarize this page"*

## Privacy Notice
- **What NEVER leaves your PC**: Screenshots (none are ever taken), password fields, blocklisted apps, sensitive windows (`.env`, `api key`, `token`, `bank`, `vault`, etc.), and all Tier 1 & Tier 2 local commands.
- **What is sent to Groq / Gemini (only when enabled & needed)**:
  - Spoken audio is sent to Groq Whisper only if cloud STT is enabled.
  - Sanitized UI element labels/roles, window title, and your spoken command are sent to Groq/Gemini only when a request passes the strict LLM gate (`paraglide/llm/gate.py`).
- **Storage**: User settings are stored in `%APPDATA%\Paraglide\config.toml`. API keys are stored in Windows Credential Manager via `keyring` (`.env` is supported for developer convenience only and is gitignored).

## Safety Features
- **Destructive-action confirmation gate**: Prompts Yes/No before `delete`, `send`, `submit`, `pay`, `wifi_off`, `lock_screen`, etc. (cannot be disabled).
- **Focus & self-protection**: Verifies foreground window identity before simulated input and refuses to target Paraglide's own windows.
- **Prompt-injection defense**: Strips invisible/control characters, wraps untrusted UI text in randomized boundaries, and validates all LLM actions against strict Pydantic schemas.
- **Global kill switch**: `Ctrl+Shift+F12` halts execution in `<100 ms`.

## License
[MIT](LICENSE)
