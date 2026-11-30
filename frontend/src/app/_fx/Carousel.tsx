"use client";

import Link from "next/link";
import { useRef, useState } from "react";
import CardArt, { type Art } from "./CardArt";
import { useFrameWhileVisible, useReducedMotion } from "./hooks";

const CARDS: { href: string; name: string; line: string; tag: string; art: Art; bg: string; ink: string }[] = [
  { href: "/redflag", name: "Blood test red flag", line: "Type three numbers from your report.", tag: "Start here", art: "flag", bg: "#b8262f", ink: "#ffd9da" },
  { href: "/multicancer", name: "Multi-cancer test law", line: "Would Medicare ever pay for you?", tag: "2029 law", art: "calendar", bg: "#0b6e74", ink: "#c9f0ea" },
  { href: "/findings", name: "What we found", line: "Draft research, including what failed.", tag: "Research", art: "stack", bg: "#33307a", ink: "#cfcdfd" },
  { href: "/screening", name: "Screenings due", line: "What US guidelines say at your age.", tag: "Five cancers", art: "rings", bg: "#f2c14e", ink: "#4a3603" },
  { href: "/blood", name: "Blood in 3D", line: "Push real-shaped red cells around.", tag: "Play", art: "cells", bg: "#4a0d13", ink: "#ff7a7e" },
  { href: "/navigator", name: "Symptom navigator", line: "Symptoms and labs read together.", tag: "Prototype", art: "pulse", bg: "#8fd8cc", ink: "#08242a" },
  { href: "/process", name: "How it was built", line: "Who did what, and what is unchecked.", tag: "Open record", art: "cursors", bg: "#12323b", ink: "#8fd8cc" },
  { href: "/assessment", name: "Lab report assessment", line: "Upload or type a full panel.", tag: "Models", art: "sheet", bg: "#e6efef", ink: "#0b6e74" },
];
const STEP = 360 / CARDS.length;

// Effect 9, the cylinder carousel: a wide ring of cards bent around in 3D. It turns slowly, takes a drag with
// momentum, leans with your scroll, and every card can be reached with the keyboard.
export default function Carousel() {
  const box = useRef<HTMLDivElement>(null);
  const drum = useRef<HTMLDivElement>(null);
  const angle = useRef(0);
  const goal = useRef<number | null>(null);
  const spin = useRef(0);
  const lastScroll = useRef<number | null>(null);
  const drag = useRef<{ x: number; moved: number; down: boolean } | null>(null);
  const [paused, setPaused] = useState(false);
  const reduced = useReducedMotion();

  useFrameWhileVisible(box, () => {
    const y = window.scrollY;
    const dy = lastScroll.current === null ? 0 : y - lastScroll.current;
    lastScroll.current = y;
    if (goal.current !== null) {
      angle.current += (goal.current - angle.current) * 0.1;
      if (Math.abs(goal.current - angle.current) < 0.2) goal.current = null;
      spin.current = 0;
    } else if (!drag.current?.down) {
      spin.current *= 0.945;
      angle.current += spin.current + (reduced || paused ? 0 : -0.11 - dy * 0.05);
    }
    const d = drum.current;
    if (!d) return;
    d.style.transform = `translateZ(calc(var(--rad) * -1)) rotateX(-9deg) rotateY(${angle.current}deg)`;
    Array.from(d.children).forEach((node, i) => {
      const facing = Math.cos(((i * STEP + angle.current) * Math.PI) / 180);
      const el = node as HTMLElement;
      el.style.setProperty("--shade", String(Math.min(0.62, (1 - facing) * 0.4)));
      el.style.pointerEvents = facing > 0.35 ? "auto" : "none";
    });
  });

  const turnTo = (i: number) => {
    const wanted = -i * STEP;
    goal.current = wanted + Math.round((angle.current - wanted) / 360) * 360;
  };
  const nudge = (dir: number) => {
    const base = goal.current ?? angle.current;
    goal.current = Math.round(base / STEP) * STEP - dir * STEP;
  };
  const release = () => {
    if (drag.current) drag.current.down = false;
  };

  return (
    <div ref={box} onPointerEnter={() => setPaused(true)} onPointerLeave={() => { setPaused(false); release(); }}>
      <div
        className="drum-view"
        onPointerDown={e => { drag.current = { x: e.clientX, moved: 0, down: true }; spin.current = 0; goal.current = null; }}
        onPointerMove={e => {
          const d = drag.current;
          if (!d?.down) return;
          const dx = e.clientX - d.x;
          d.x = e.clientX;
          d.moved += Math.abs(dx);
          angle.current += dx * 0.24;
          spin.current = dx * 0.2;
        }}
        onPointerUp={release}
        onPointerCancel={release}
        onClickCapture={e => { if (drag.current && drag.current.moved > 8) e.preventDefault(); }}
      >
        <div ref={drum} className="drum">
          {CARDS.map((c, i) => (
            <div key={c.href} className="drum-slot" style={{ transform: `rotateY(${i * STEP}deg) translateZ(var(--rad))` }}>
              <Link href={c.href} className="drum-card" style={{ background: c.bg, color: c.bg === "#f2c14e" || c.bg === "#8fd8cc" || c.bg === "#e6efef" ? "#08242a" : "#fff" }} onFocus={() => turnTo(i)} draggable={false}>
                <span className="drum-art" style={{ color: c.ink }}><CardArt art={c.art} /></span>
                <span className="drum-text">
                  <span className="drum-tag">{c.tag}</span>
                  <span className="display">{c.name}</span>
                  <span>{c.line}</span>
                </span>
              </Link>
              <div className="drum-back" style={{ background: c.bg }} aria-hidden="true" />
            </div>
          ))}
        </div>
      </div>
      <div className="drum-buttons">
        <button type="button" className="btn-ghost" onClick={() => nudge(-1)} aria-label="Turn to the previous card">&larr;</button>
        <button type="button" className="btn-ghost" onClick={() => nudge(1)} aria-label="Turn to the next card">&rarr;</button>
      </div>
    </div>
  );
}
