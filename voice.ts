/**
 * Voice dictation for pi (Apple Silicon).
 *
 * Two capture paths, one transcription pipeline:
 *
 *   1. Local mic  — ctrl+shift+r (or /voice) toggles ffmpeg/avfoundation recording.
 *      Needs mic permission for the host terminal app.
 *
 *   2. Web capture — a token-gated HTTP server (fixed port 8675) serves a
 *      record page. Open it on your phone (Tailscale/LAN) or any desktop
 *      browser, record there, audio POSTs back and lands in the prompt.
 *      No macOS mic permission involved.
 *
 * Transcription runs locally via a persistent mlx-audio worker
 * (cohere-transcribe-2.0-nano-8bit). Nothing is sent to the model unless
 * you ask with a spoken command:
 *
 *   "send it" / "send that"    - submit the transcribed prompt
 *   "scratch that" / "cancel"  - discard this transcription
 *   "clear the prompt"         - wipe the editor
 *   "think up" / "think harder"   - thinking level up
 *   "think down" / "think less"   - thinking level down
 *   "stop listening"           - stop recording (transcript discarded)
 *
 * Requirements: ffmpeg, and the voice-asr-venv python env with mlx-audio
 * (see voice-asr-worker.py next to this file).
 */

import { spawn, type ChildProcess } from "node:child_process";
import * as http from "node:http";
import { homedir, tmpdir } from "node:os";
import { join } from "node:path";
import {
	getAgentDir,
	type ExtensionAPI,
} from "@earendil-works/pi-coding-agent";

// ---------------------------------------------------------------------------
// Config
// ---------------------------------------------------------------------------
const MIC_DEVICE = "2"; // avfoundation audio index: 2 = MacBook Pro mic, 1 = Bumblebee II USB
const MODEL_ID = "mlx-community/cohere-transcribe-2.0-nano-8bit";
const LANGUAGE = "en"; // set to undefined to let the model auto-detect
const VENV_PYTHON = join(homedir(), ".pi/agent/voice-asr-venv/bin/python");
const WORKER_SCRIPT = () => join(getAgentDir(), "extensions", "voice-asr-worker.py");
const WEB_PORT = 8675; // fixed so the phone bookmark survives sessions
/** Stable token file: the bookmark on your phone keeps working across sessions. */
const TOKEN_FILE = () => join(getAgentDir(), "extensions", "voice-web-token");

function loadToken(): string {
	const tokenFile = TOKEN_FILE();
	try {
		const t = require("node:fs").readFileSync(tokenFile, "utf8").trim();
		if (/^[0-9a-f]{16,}$/.test(t)) return t;
	} catch {
		/* first run */
	}
	const t = require("node:crypto").randomBytes(8).toString("hex");
	try {
		require("node:fs").writeFileSync(tokenFile, t + "\n", { mode: 0o600 });
	} catch {
		/* best effort */
	}
	return t;
}

const THINKING_LEVELS = ["off", "minimal", "low", "medium", "high", "xhigh", "max"] as const;

/** Spoken command table: phrases (tail match) -> action id. */
const COMMANDS: { phrases: string[]; action: string }[] = [
	{ phrases: ["send it", "send that", "send this"], action: "send" },
	{ phrases: ["scratch that", "cancel"], action: "discard" },
	{ phrases: ["clear the prompt"], action: "clear" },
	{ phrases: ["think up", "think harder"], action: "think_up" },
	{ phrases: ["think down", "think less"], action: "think_down" },
	{ phrases: ["stop listening"], action: "stop" },
];

/** Max edit distance (on the normalized tail) to still accept a phrase. */
const FUZZY_TOLERANCE = 2;

// ---------------------------------------------------------------------------
// Types for the pieces of ctx.ui we use
// ---------------------------------------------------------------------------
interface VoiceUi {
	setStatus(key: string, value?: string): void;
	setEditorText(text: string): void;
	getEditorText(): string;
	notify(message: string, level?: string): void;
}

// ---------------------------------------------------------------------------
// State
// ---------------------------------------------------------------------------
let ffmpegProc: ChildProcess | null = null;
let recording = false;
let clipPath: string | null = null;
let workerProc: ChildProcess | null = null;
let workerReady = false;
let workerBusy = false;
let workerBuf = "";
let server: http.Server | null = null;
let serverToken = loadToken();
let serverBusy = false;
/** Rolling tail of worker stderr, kept only to enrich failure messages. */
let workerStderrTail = "";

// ---------------------------------------------------------------------------
// Worker (persistent python process, model stays warm)
// ---------------------------------------------------------------------------
function startWorker(): ChildProcess {
	const proc = spawn(VENV_PYTHON, [WORKER_SCRIPT(), MODEL_ID], { stdio: ["pipe", "pipe", "pipe"] });
	workerReady = false;
	workerBuf = "";
	proc.stdout!.on("data", (chunk: Buffer) => {
		workerBuf += chunk.toString();
		let idx: number;
		while ((idx = workerBuf.indexOf("\n")) !== -1) {
			const line = workerBuf.slice(0, idx).trim();
			workerBuf = workerBuf.slice(idx + 1);
			if (!line) continue;
			try {
				const msg = JSON.parse(line) as { ok?: boolean; ready?: boolean };
				if (msg.ok && msg.ready) workerReady = true;
			} catch {
				// ignore malformed lines
			}
		}
	});
	proc.stderr!.on("data", (chunk: Buffer) => {
		// Swallowed: mlx_audio logs model-loading noise here. Keep a short tail
		// so failures can say WHY, but never print unprompted.
		workerStderrTail = (workerStderrTail + chunk.toString()).slice(-600);
	});
	proc.on("exit", () => {
		workerProc = null;
		workerReady = false;
		workerBusy = false;
	});
	return proc;
}

function ensureWorker(): ChildProcess {
	if (!workerProc) workerProc = startWorker();
	return workerProc;
}

/** Send a clip to the worker and resolve with its transcript. */
function transcribe(path: string, timeoutMs = 60_000): Promise<string> {
	return new Promise((resolve, reject) => {
		const worker = ensureWorker();
		if (workerBusy) return reject(new Error("Transcription already in progress"));
		workerBusy = true;
		workerStderrTail = "";

		const timer = setTimeout(() => cleanup(new Error("Transcription timed out")), timeoutMs);

		const onData = (chunk: Buffer) => {
			workerBuf += chunk.toString();
			let idx: number;
			while ((idx = workerBuf.indexOf("\n")) !== -1) {
				const line = workerBuf.slice(0, idx).trim();
				workerBuf = workerBuf.slice(idx + 1);
				if (!line) continue;
				let msg: { ok?: boolean; ready?: boolean; text?: string; error?: string };
				try {
					msg = JSON.parse(line);
				} catch {
					continue;
				}
				if (msg.ready) continue; // startup handshake
				cleanup(null, msg);
				return;
			}
		};
		const onErr = (err: Error) => cleanup(err);
		const onExit = () => {
			if (workerBusy) {
				cleanup(new Error(
					`Worker process exited unexpectedly${workerStderrTail.trim() ? `: …${workerStderrTail.trim().slice(-300)}` : ""}`,
				));
			}
		};

		function cleanup(err: Error | null, msg?: { ok?: boolean; text?: string; error?: string }) {
			clearTimeout(timer);
			workerBusy = false;
			worker.stdout!.off("data", onData);
			worker.off("error", onErr);
			worker.off("exit", onExit);
			if (err) return reject(err);
			if (msg?.ok && typeof msg.text === "string") return resolve(msg.text);
			reject(new Error(msg?.error ?? "Transcription failed"));
		}

		worker.stdout!.on("data", onData);
		worker.on("error", onErr);
		worker.on("exit", onExit);
		worker.stdin!.write(JSON.stringify({ path, ...(LANGUAGE ? { language: LANGUAGE } : {}) }) + "\n");
	});
}

// ---------------------------------------------------------------------------
// Local recording (ffmpeg / avfoundation)
// ---------------------------------------------------------------------------
function startRecording(ui: VoiceUi): void {
	clipPath = join(tmpdir(), `pi-voice-${process.pid}-${Date.now()}.wav`);
	const args = [
		"-f", "avfoundation",
		"-i", `:${MIC_DEVICE}`,
		"-ar", "16000",
		"-ac", "1",
		"-sample_fmt", "s16",
		"-loglevel", "error",
		"-y", clipPath,
	];
	const proc = spawn("ffmpeg", args, { stdio: ["pipe", "pipe", "pipe"] });
	let errOutput = "";
	proc.stderr!.on("data", (c: Buffer) => (errOutput += c.toString()));
	proc.on("exit", (code) => {
		if (recording && code !== 0 && code !== 255) {
			// 255 is ffmpeg's normal exit on SIGTERM / 'q'
			recording = false;
			ui.setStatus("voice");
			ui.notify(
				`Voice recording failed (ffmpeg exit ${code}). Check mic device index "${MIC_DEVICE}" and mic permissions. ${errOutput.trim().slice(0, 200)}`,
				"error",
			);
		}
	});
	proc.on("error", (err) => {
		recording = false;
		ui.setStatus("voice");
		ui.notify(`Could not start ffmpeg: ${err.message}. Install with: brew install ffmpeg`, "error");
	});
	ffmpegProc = proc;
	recording = true;
	ui.setStatus("voice", "🎙 recording… (ctrl+shift+r to stop)");
}

async function stopRecording(): Promise<void> {
	const proc = ffmpegProc;
	recording = false;
	ffmpegProc = null;
	if (!proc || !clipPath) return;
	// Ask ffmpeg to finish cleanly so the wav trailer is written.
	try {
		proc.stdin!.write("q");
	} catch {
		/* stdin may already be gone */
	}
	await new Promise<void>((resolve) => {
		const timer = setTimeout(() => {
			try { proc.kill("SIGKILL"); } catch { /* already gone */ }
		}, 1500);
		proc.on("exit", () => { clearTimeout(timer); resolve(); });
	});
}

// ---------------------------------------------------------------------------
// Spoken commands
// ---------------------------------------------------------------------------
function normalize(text: string): string {
	return text.toLowerCase().replace(/[^a-z0-9\s]/g, "").replace(/\s+/g, " ").trim();
}

/** Small Levenshtein for fuzzy tail matching. */
function editDistance(a: string, b: string): number {
	const dp = Array.from({ length: b.length + 1 }, (_, i) => i);
	for (let i = 1; i <= a.length; i++) {
		let prev = dp[0]!;
		dp[0] = i;
		for (let j = 1; j <= b.length; j++) {
			const tmp = dp[j]!;
			dp[j] = Math.min(dp[j]! + 1, dp[j - 1]! + 1, prev + (a[i - 1] === b[j - 1] ? 0 : 1));
			prev = tmp;
		}
	}
	return dp[b.length]!;
}

/**
 * Returns { action, remainder } if the transcript tail matches a spoken
 * command, else null. The remainder is the transcript without the command.
 */
function parseCommand(raw: string): { action: string; remainder: string } | null {
	const words = normalize(raw).split(" ").filter(Boolean);
	const rawWords = raw.split(/\s+/).filter(Boolean);
	if (words.length === 0 || rawWords.length === 0) return null;
	// Try tails of 1..4 words against each phrase.
	for (let take = Math.min(4, words.length); take >= 1; take--) {
		const tail = words.slice(words.length - take).join(" ");
		for (const cmd of COMMANDS) {
			for (const phrase of cmd.phrases) {
				const dist = editDistance(tail, phrase);
				if (dist <= (phrase.length > 8 ? FUZZY_TOLERANCE : 1)) {
					// Strip the same number of trailing words from the RAW
					// transcript so casing/punctuation survive.
					const keep = Math.max(0, rawWords.length - take);
					const remainder = rawWords.slice(0, keep).join(" ");
					return { action: cmd.action, remainder };
				}
			}
		}
	}
	return null;
}

/**
 * Shared transcript handling for both capture paths. Returns a short
 * description of the action taken (also used as the web response).
 */
function applyTranscript(pi: ExtensionAPI, ui: VoiceUi, transcript: string): string {
	const match = parseCommand(transcript);

	if (match) {
		const { action, remainder } = match;
		switch (action) {
			case "send": {
				// Fill the prompt, then submit exactly what the prompt holds.
				const current = ui.getEditorText();
				const merged = current.trim() ? `${current.trimEnd()} ${remainder}`.trim() : remainder;
				ui.setEditorText("");
				if (merged) pi.sendUserMessage(merged);
				return `sent: "${merged}"`;
			}
			case "discard":
				return "discarded";
			case "clear":
				ui.setEditorText("");
				return "prompt cleared";
			case "think_up":
			case "think_down": {
				const cur = pi.getThinkingLevel();
				const idx = THINKING_LEVELS.indexOf(cur as (typeof THINKING_LEVELS)[number]);
				const base = idx === -1 ? THINKING_LEVELS.indexOf("medium") : idx;
				const next = THINKING_LEVELS[
					Math.min(THINKING_LEVELS.length - 1, Math.max(0, base + (action === "think_up" ? 1 : -1)))
				];
				pi.setThinkingLevel(next);
				return `thinking level: ${next}`;
			}
			case "stop":
				return "stopped";
		}
	}

	// Plain dictation: append to the prompt.
	const current = ui.getEditorText();
	const separator = current && !/\s$/.test(current) ? " " : "";
	ui.setEditorText(current + separator + transcript);
	return "added to prompt";
}

// ---------------------------------------------------------------------------
// Web capture server
// ---------------------------------------------------------------------------
const PAGE_HTML = (token: string) => `<!doctype html>
<html><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>pi voice</title>
<style>
 body{background:#111;color:#eee;font-family:-apple-system,sans-serif;display:flex;flex-direction:column;align-items:center;justify-content:center;height:100vh;margin:0}
 button{width:160px;height:160px;border-radius:50%;border:none;font-size:1.1em;color:#fff;cursor:pointer}
 .idle{background:#e11d48}.rec{background:#16a34a;animation:pulse 1.2s infinite}
 @keyframes pulse{50%{opacity:.6}}
 #out{margin-top:1.5em;min-height:3em;max-width:80vw;white-space:pre-wrap;color:#9ca3af;font-size:.95em}
 #act{color:#34d399;margin-top:.5em;min-height:1.2em}
</style></head><body>
<button id="b" class="idle">record</button>
<div id="out"></div><div id="act"></div>
<script>
const T=${JSON.stringify(token)};let media,chunks=[],busy=false;
const b=document.getElementById('b'),out=document.getElementById('out'),act=document.getElementById('act');
b.onclick=async()=>{
 if(busy)return;
 if(media&&media.state==='recording'){media.stop();return}
 try{const s=await navigator.mediaDevices.getUserMedia({audio:true});
  media=new MediaRecorder(s);chunks=[];
  media.ondataavailable=e=>chunks.push(e.data);
  media.onstop=async()=>{
   s.getTracks().forEach(t=>t.stop());b.className='idle';b.textContent='record';
   busy=true;out.textContent='transcribing…';act.textContent='';
   const blob=new Blob(chunks);
   try{const r=await fetch('/audio?t='+T,{method:'POST',body:blob});
    const j=await r.json();
    out.textContent=j.text?('“'+j.text+'”'):('error: '+j.error);
    act.textContent=j.action||'';
   }catch(e){out.textContent='upload failed: '+e}
   busy=false;
  };
  media.start();b.className='rec';b.textContent='stop';out.textContent='';
 }catch(e){out.textContent='mic access denied: '+e}
};
</script></body></html>`;

function localUrls(port: number): Promise<string[]> {
	return new Promise((resolve) => {
		const execFile = require("node:child_process").execFile;
		const ips = new Set<string>();
		execFile("tailscale", ["ip", "-4"], (err: Error | null, stdout: string) => {
			if (!err) for (const line of stdout.split("\n")) {
				const ip = line.trim();
				if (ip) ips.add(ip);
			}
			execFile("ipconfig", ["getifaddr", "en0"], (err2: Error | null, stdout2: string) => {
				const lan = stdout2?.trim();
				if (!err2 && lan) ips.add(lan);
				resolve([...ips]);
			});
		});
	});
}

function startWebServer(pi: ExtensionAPI, ui: VoiceUi): void {
	if (server) return;
	const srv = http.createServer(async (req, res) => {
		const url = new URL(req.url ?? "/", `http://localhost:${WEB_PORT}`);
		if (url.searchParams.get("t") !== serverToken) {
			res.writeHead(403).end("forbidden");
			return;
		}
		if (req.method === "GET") {
			res.writeHead(200, { "content-type": "text/html; charset=utf-8" });
			res.end(PAGE_HTML(serverToken));
			return;
		}
		if (req.method === "POST" && url.pathname === "/audio") {
			if (serverBusy) {
				res.writeHead(429, { "content-type": "application/json" });
				res.end(JSON.stringify({ error: "a transcription is already in progress" }));
				return;
			}
			serverBusy = true;
			ui.setStatus("voice", "⏳ transcribing (web)…");
			const chunks: Buffer[] = [];
			let size = 0;
			let aborted = false;
			req.on("data", (c: Buffer) => {
				size += c.length;
				if (size > 25 * 1024 * 1024) {
					aborted = true;
					req.destroy();
				} else chunks.push(c);
			});
			req.on("end", async () => {
				const reply = (payload: { text?: string; error?: string; action?: string }) => {
					res.writeHead(payload.error ? 500 : 200, { "content-type": "application/json" });
					res.end(JSON.stringify(payload));
					ui.setStatus("voice");
					serverBusy = false;
				};
				if (aborted || chunks.length === 0) return reply({ error: "empty upload" });
				const inPath = join(tmpdir(), `pi-voice-web-${Date.now()}.webm`);
				const wavPath = inPath.replace(/\.webm$/, ".wav");
				try {
					const fs = await import("node:fs");
					fs.writeFileSync(inPath, Buffer.concat(chunks));
					await new Promise<void>((resolve, reject) => {
						const ff = spawn("ffmpeg", ["-i", inPath, "-ar", "16000", "-ac", "1", "-sample_fmt", "s16", "-y", wavPath], { stdio: ["ignore", "ignore", "pipe"] });
						let err = "";
						ff.stderr!.on("data", (c: Buffer) => (err += c.toString()));
						ff.on("exit", (code) => (code === 0 ? resolve() : reject(new Error(`ffmpeg convert failed: ${err.slice(-300)}`))));
						ff.on("error", reject);
					});
					const text = await transcribe(wavPath);
					const action = text.trim() ? applyTranscript(pi, ui, text) : "";
					reply({ text, action });
				} catch (err) {
					reply({ error: (err as Error).message });
				} finally {
					try { (await import("node:fs")).unlinkSync(inPath); } catch { /* ignore */ }
					try { (await import("node:fs")).unlinkSync(wavPath); } catch { /* ignore */ }
				}
			});
			return;
		}
		res.writeHead(404).end();
	});
	srv.on("error", (err: NodeJS.ErrnoException) => {
		server = null;
		if (err.code === "EADDRINUSE") {
			ui.notify(`Voice web server: port ${WEB_PORT} already in use (another pi session?). ctrl+shift+r still works.`, "warning");
		} else {
			ui.notify(`Voice web server failed: ${err.message}`, "error");
		}
	});
	srv.listen(WEB_PORT, "0.0.0.0", async () => {
		server = srv;
		const ips = await localUrls(WEB_PORT);
		const urls = (ips.length ? ips : ["localhost"]).map((ip) => `http://${ip}:${WEB_PORT}/?t=${serverToken}`);
		ui.notify(`Voice web capture:\n${urls.join("\n")}`, "info");
	});
}

// ---------------------------------------------------------------------------
// Extension entry point
// ---------------------------------------------------------------------------
export default function voiceDictation(pi: ExtensionAPI) {
	async function toggleDictation(ctx: { hasUI: boolean; ui: VoiceUi }): Promise<void> {
		if (!ctx.hasUI) return;

		if (!recording) {
			startRecording(ctx.ui);
			return;
		}

		await stopRecording();
		const path = clipPath;
		clipPath = null;
		ctx.ui.setStatus("voice", "⏳ transcribing…");

		let transcript: string;
		try {
			transcript = await transcribe(path!);
		} catch (err) {
			ctx.ui.setStatus("voice");
			ctx.ui.notify(`Voice transcription failed: ${(err as Error).message}`, "error");
			return;
		} finally {
			// Best-effort cleanup of the temp clip.
			try {
				const fs = await import("node:fs");
				fs.unlinkSync(path!);
			} catch {
				/* ignore */
			}
		}

		if (!transcript.trim()) {
			// Silence: heard nothing usable, so change nothing and say nothing.
			ctx.ui.setStatus("voice");
			return;
		}

		ctx.ui.setStatus("voice");
		const outcome = applyTranscript(pi, ctx.ui, transcript);
		// Quiet by default: the transcript itself is the feedback. Only surface
		// invisible actions (thinking-level changes) as a notification.
		if (outcome.startsWith("thinking level")) ctx.ui.notify(`voice: ${outcome}`, "info");
	}

	pi.registerShortcut("ctrl+shift+r", {
		description: "Voice: start/stop dictation",
		handler: toggleDictation,
	});

	pi.registerCommand("voice", {
		description: "Toggle voice dictation recording (same as ctrl+shift+r)",
		handler: async (_args, ctx) => toggleDictation(ctx),
	});

	pi.registerCommand("voice-web", {
		description: "Show the voice web capture URL for this session",
		handler: async (_args, ctx) => {
			if (!server) startWebServer(pi, ctx.ui);
			const ips = await localUrls(WEB_PORT);
			const urls = (ips.length ? ips : ["localhost"]).map((ip) => `http://${ip}:${WEB_PORT}/?t=${serverToken}`);
			ctx.ui.notify(`Voice web capture:\n${urls.join("\n")}`, "info");
		},
	});

	pi.on("session_start", (_event, ctx) => {
		if (ctx.hasUI) {
			startWebServer(pi, ctx.ui);
		}
	});
}
