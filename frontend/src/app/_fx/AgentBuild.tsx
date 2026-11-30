"use client";

import { useEffect, useRef, type ReactNode } from "react";
import { LogoMark } from "./Logo";
import Mascot from "./Mascot";
import { sectionProgress, useFrameWhileVisible, useReducedMotion } from "./hooks";

const W = 1120, H = 660;

type Piece = { id: string; who: string; color: string; x: number; y: number; w: number; h: number; from: [number, number]; open?: boolean; body: ReactNode };

// What gets assembled is how the research was actually done, including who did what and what is still missing.
const PIECES: Piece[] = [
  { id: "bar", who: "AI · layout", color: "#8fd8cc", x: 24, y: 20, w: 1072, h: 62, from: [-260, -220], body: <div className="ab-bar"><LogoMark className="w-8 h-8" ring="#08242a" /><b>oncovision</b><span>research record</span></div> },
  { id: "goal", who: "Palash · the question", color: "#ff5a5f", x: 24, y: 104, w: 560, h: 148, from: [-640, 90], body: <p className="ab-title display">Find cancer risk early and cheaply, from what people already have.</p> },
  { id: "bars", who: "Rule · pass marks first", color: "#f2c14e", x: 606, y: 104, w: 270, h: 148, from: [120, -470], body: <div className="ab-card"><b>Pass marks first</b><p>Each test&rsquo;s bar was saved in the public history before it ran.</p></div> },
  { id: "stat", who: "Claude · analysis", color: "#b9a7ff", x: 898, y: 104, w: 198, h: 260, from: [520, -80], body: <div className="ab-stat"><b>2.1M</b><p>US adults 50+ with the red flag, 2017 to March 2020</p></div> },
  { id: "chart", who: "Claude · analysis", color: "#b9a7ff", x: 24, y: 274, w: 340, h: 214, from: [-520, 420], body: <div className="ab-card"><b>81% report no anaemia treatment</b><div className="ab-chart">{[81, 70, 77].map((v, i) => <span key={v} style={{ height: `${v}%` }}><i>{v}%</i><em>{["all", "any iron", "regulars"][i]}</em></span>)}</div></div> },
  { id: "ai", who: "Claude · drafts", color: "#b9a7ff", x: 386, y: 274, w: 236, h: 214, from: [-80, 520], body: <div className="ab-card"><b>An AI wrote code and drafts</b><p>This is disclosed. An AI cannot be an author, so the person answers for the work.</p></div> },
  { id: "check", who: "Second AI · re-check", color: "#7cc4ff", x: 644, y: 274, w: 232, h: 214, from: [640, 330], body: <div className="ab-card"><b>A second AI redid version one</b><p>It caught real errors, including a rule taken from a draft bill instead of the law.</p></div> },
  { id: "gone", who: "Replication · newer data", color: "#ff5a5f", x: 24, y: 510, w: 340, h: 128, from: [-600, 140], body: <div className="ab-card red"><b>Withdrawn: 2 claims</b><p>They did not hold in newer survey years. The failures stay on record.</p></div> },
  { id: "human", who: "Wanted · a second person", color: "#eaf6f4", x: 386, y: 510, w: 236, h: 128, from: [60, 320], open: true, body: <div className="ab-card open"><b>Human re-run</b><p>Not done yet.</p></div> },
  { id: "doctor", who: "Wanted · a clinician", color: "#eaf6f4", x: 644, y: 510, w: 232, h: 128, from: [300, 330], open: true, body: <div className="ab-card open"><b>Doctor&rsquo;s review</b><p>Not done yet.</p></div> },
  { id: "hemi", who: "AI · mascot", color: "#ff8a8e", x: 898, y: 386, w: 198, h: 252, from: [420, 380], body: <div className="ab-hemi"><Mascot /></div> },
];

const IDLE = [{ who: "Proofreader", color: "#7ee0a1" }, { who: "Fact check", color: "#f2c14e" }, { who: "Layout", color: "#8fd8cc" }];

const Pointer = () => <svg viewBox="0 0 16 18" width="20" height="22"><path d="M1 1l13 8.2-6.1 1.1L5 16.4z" fill="currentColor" stroke="#08242a" strokeWidth="1" /></svg>;

// Effect 10, the agentic build: labelled cursors drag each block into place, with selection boxes while they work.
export default function AgentBuild() {
  const section = useRef<HTMLElement>(null);
  const fit = useRef<HTMLDivElement>(null);
  const board = useRef<HTMLDivElement>(null);
  const count = useRef<HTMLSpanElement>(null);
  const eased = useRef(0);
  const reduced = useReducedMotion();

  useEffect(() => {
    const el = fit.current, b = board.current;
    if (!el || !b) return;
    const size = () => {
      const k = Math.min(1, el.clientWidth / W, (window.innerHeight - 190) / H);
      b.style.transform = `scale(${k})`;
      el.style.height = `${H * k}px`;
      b.style.left = `${Math.max(0, (el.clientWidth - W * k) / 2)}px`;
    };
    const ro = new ResizeObserver(size);
    ro.observe(el);
    window.addEventListener("resize", size);
    return () => { ro.disconnect(); window.removeEventListener("resize", size); };
  }, []);

  useFrameWhileVisible(section, now => {
    const s = section.current, b = board.current;
    if (!s || !b) return;
    eased.current += (sectionProgress(s) - eased.current) * 0.14;
    const p = Math.min(1, eased.current / 0.9);
    let placed = 0;
    PIECES.forEach((piece, i) => {
      const el = b.querySelector<HTMLElement>(`[data-piece="${piece.id}"]`);
      if (!el) return;
      // pieces overlap in time, so several cursors are always working at once
      const t = Math.min(1, Math.max(0, (p * (PIECES.length + 2.2) - i * 0.92) / 2.6));
      const e = 1 - Math.pow(1 - t, 3);
      const wobble = (1 - e) * Math.sin(now / 260 + i * 2.1) * 12;
      el.style.transform = `translate(${(1 - e) * piece.from[0] + wobble}px, ${(1 - e) * piece.from[1]}px) rotate(${(1 - e) * (piece.from[0] > 0 ? 9 : -9)}deg) scale(${0.86 + 0.14 * e})`;
      el.style.opacity = String(Math.min(1, t * 3));
      el.dataset.state = t <= 0 ? "waiting" : t < 0.995 ? "dragging" : "placed";
      if (t >= 0.995 && !piece.open) placed++;
    });
    b.querySelectorAll<HTMLElement>("[data-idle]").forEach((el, i) => {
      const t = now / 1000 + i * 2.4;
      el.style.transform = `translate(${W / 2 + Math.sin(t * 0.43 + i) * 470}px, ${H / 2 + Math.cos(t * 0.61 + i * 2) * 270}px)`;
      el.style.opacity = p > 0.98 ? "0" : "1";
    });
    if (count.current) count.current.textContent = String(placed);
  }, !reduced);

  const total = PIECES.filter(p => !p.open).length;
  return (
    <section ref={section} className={reduced ? "build still" : "build"}>
      <div className="build-sticky">
        <div className="build-head">
          <h1 className="display">How this was built and checked</h1>
          <p>Scroll. <span ref={count} className="data">{reduced ? total : 0}</span> of {total} done. Two are still empty on purpose.</p>
        </div>
        <div ref={fit} className="build-fit">
          <div ref={board} className="build-board">
            {PIECES.map(p => (
              <div key={p.id} data-piece={p.id} data-state={reduced ? "placed" : "waiting"} data-open={p.open ? "true" : "false"} className="ab-piece" style={{ left: p.x, top: p.y, width: p.w, height: p.h, ["--who" as string]: p.color }}>
                {p.body}
                <span className="ab-select" aria-hidden="true">
                  <i /><i /><i /><i /><i /><i /><i /><i />
                  <small>{p.w} &times; {p.h}</small>
                </span>
                <span className="ab-cursor" aria-hidden="true"><Pointer /><span>{p.who}</span></span>
              </div>
            ))}
            {!reduced && IDLE.map(c => (
              <span key={c.who} data-idle className="ab-idle" style={{ color: c.color }} aria-hidden="true"><Pointer /><span style={{ background: c.color }}>{c.who}</span></span>
            ))}
          </div>
        </div>
      </div>
    </section>
  );
}
