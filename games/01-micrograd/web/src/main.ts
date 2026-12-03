const KEY_A = 0x0001;
const KEY_B = 0x0002;
const KEY_SELECT = 0x0004;
const KEY_START = 0x0008;
const KEY_RIGHT = 0x0010;
const KEY_LEFT = 0x0020;
const KEY_UP = 0x0040;
const KEY_DOWN = 0x0080;
const KEY_R = 0x0100;
const KEY_L = 0x0200;

const KEYMAP: Record<string, number> = {
  ArrowUp: KEY_UP,
  ArrowDown: KEY_DOWN,
  ArrowLeft: KEY_LEFT,
  ArrowRight: KEY_RIGHT,
  z: KEY_A,
  Z: KEY_A,
  x: KEY_B,
  X: KEY_B,
  Enter: KEY_START,
  Shift: KEY_SELECT,
  q: KEY_L,
  Q: KEY_L,
  w: KEY_R,
  W: KEY_R,
};

const PAD: Record<string, number> = {
  up: KEY_UP,
  down: KEY_DOWN,
  left: KEY_LEFT,
  right: KEY_RIGHT,
  a: KEY_A,
  b: KEY_B,
  start: KEY_START,
  select: KEY_SELECT,
  l: KEY_L,
  r: KEY_R,
};

type Exports = {
  memory: WebAssembly.Memory;
  game_init: () => void;
  game_tick: (keys: number) => void;
  fb_ptr: () => number;
  pal_ptr: () => number;
  sfx_seq: () => number;
  sfx_id: () => number;
};

const SFX_FREQ = [523, 784, 146, 659, 988, 392];

function play_sfx(id: number) {
  const AC = window.AudioContext || (window as unknown as { webkitAudioContext: typeof AudioContext }).webkitAudioContext;
  if (!AC) {
    return;
  }
  const ctx = play_sfx.ctx || new AC();
  play_sfx.ctx = ctx;
  if (ctx.state === "suspended") {
    void ctx.resume();
  }
  const osc = ctx.createOscillator();
  const gain = ctx.createGain();
  osc.type = id === 2 ? "square" : "triangle";
  osc.frequency.value = SFX_FREQ[id] ?? 440;
  const t = ctx.currentTime;
  gain.gain.setValueAtTime(0.0001, t);
  gain.gain.exponentialRampToValueAtTime(0.04, t + 0.01);
  gain.gain.exponentialRampToValueAtTime(0.0001, t + (id === 4 ? 0.28 : 0.09));
  osc.connect(gain);
  gain.connect(ctx.destination);
  osc.start(t);
  osc.stop(t + (id === 4 ? 0.3 : 0.1));
}
play_sfx.ctx = null as AudioContext | null;

function rgb15(p: number): [number, number, number] {
  const r = (p & 31) * 255;
  const g = ((p >> 5) & 31) * 255;
  const b = ((p >> 10) & 31) * 255;
  return [(r / 31) | 0, (g / 31) | 0, (b / 31) | 0];
}

async function main() {
  const canvas = document.getElementById("screen") as HTMLCanvasElement;
  const ctx = canvas.getContext("2d");
  if (!ctx) {
    throw new Error("canvas");
  }
  const img = ctx.createImageData(240, 160);
  const res = await WebAssembly.instantiateStreaming(fetch("/micrograd.wasm"), {});
  const exp = res.instance.exports as unknown as Exports;
  exp.game_init();

  let keys = 0;
  const down = (code: string) => {
    const bit = KEYMAP[code];
    if (bit) {
      keys |= bit;
    }
  };
  const up = (code: string) => {
    const bit = KEYMAP[code];
    if (bit) {
      keys &= ~bit;
    }
  };

  window.addEventListener("keydown", (e) => {
    if (KEYMAP[e.key] || KEYMAP[e.code]) {
      e.preventDefault();
    }
    down(e.key);
    down(e.code);
  });
  window.addEventListener("keyup", (e) => {
    up(e.key);
    up(e.code);
  });

  document.querySelectorAll<HTMLButtonElement>("[data-key]").forEach((btn) => {
    const bit = PAD[btn.dataset.key || ""];
    if (!bit) {
      return;
    }
    const press = (ev: Event) => {
      ev.preventDefault();
      keys |= bit;
    };
    const release = (ev: Event) => {
      ev.preventDefault();
      keys &= ~bit;
    };
    btn.addEventListener("mousedown", press);
    btn.addEventListener("mouseup", release);
    btn.addEventListener("mouseleave", release);
    btn.addEventListener("touchstart", press, { passive: false });
    btn.addEventListener("touchend", release);
    btn.addEventListener("touchcancel", release);
  });

  let heard = 0;
  const frame = () => {
    exp.game_tick(keys);
    if (typeof exp.sfx_seq === "function") {
      const seq = exp.sfx_seq();
      if (seq !== heard) {
        heard = seq;
        play_sfx(exp.sfx_id());
      }
    }
    const mem = new Uint8Array(exp.memory.buffer);
    const fb = exp.fb_ptr();
    const pal = exp.pal_ptr();
    const pix = img.data;
    for (let i = 0; i < 240 * 160; i++) {
      const idx = mem[fb + i];
      const p = mem[pal + idx * 2] | (mem[pal + idx * 2 + 1] << 8);
      const [r, g, b] = rgb15(p);
      const o = i * 4;
      pix[o] = r;
      pix[o + 1] = g;
      pix[o + 2] = b;
      pix[o + 3] = 255;
    }
    ctx.putImageData(img, 0, 0);
    requestAnimationFrame(frame);
  };
  requestAnimationFrame(frame);
}

main().catch((err) => {
  const canvas = document.getElementById("screen");
  if (canvas) {
    canvas.replaceWith(Object.assign(document.createElement("p"), { textContent: String(err) }));
  }
});
