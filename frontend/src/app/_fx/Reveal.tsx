"use client";

import Link from "next/link";
import { useRef } from "react";
import Mascot from "./Mascot";
import Scene from "./three/Scene";
import { particleSculpture } from "./three/particles";
import { useScrollProgress } from "./useScrollProgress";

const ease = (t: number) => (t < 0.5 ? 4 * t * t * t : 1 - Math.pow(-2 * t + 2, 3) / 2);
const clamp = (t: number) => Math.min(1, Math.max(0, t));

// Effect 8, the clip-path reveal: a thin rounded window between two words grows until it is the whole screen while the
// words slide out of its way. Inside it is effect 4, the logo made of particles.
export default function Reveal() {
  const section = useRef<HTMLElement>(null);
  const stage = useRef<HTMLDivElement>(null);

  useScrollProgress(section, p => {
    const el = stage.current;
    if (!el) return;
    const open = ease(clamp(p / 0.62));
    el.style.setProperty("--open", open.toFixed(4));
    el.style.setProperty("--copy", clamp((p - 0.5) / 0.2).toFixed(4));
    el.dataset.open = p > 0.56 ? "true" : "false";
  });

  return (
    <section ref={section} className="reveal">
      <div ref={stage} className="reveal-stage" data-open="false">
        <h1 className="reveal-title display" aria-label="Read your blood test twice.">
          <span aria-hidden="true" className="reveal-word left">Read it</span>
          <span aria-hidden="true" className="reveal-word right">twice.</span>
        </h1>
        <div className="reveal-intro">
          <p>Your routine blood test may already hold a warning.</p>
          <div className="reveal-actions">
            <Link href="/redflag" className="btn-solid">Check my numbers</Link>
            <span className="reveal-hint" aria-hidden="true">Scroll to open</span>
          </div>
        </div>

        <div className="reveal-window">
          <Scene setup={particleSculpture} className="reveal-scene" />
          <div className="reveal-copy">
            <h2 className="display">The warning may already be on your report.</h2>
            <p>
              In the 2017 to 2020 US survey, about 2.1 million adults over 50 had a blood result that a guideline says to look into.
              Most reported no treatment for it.
            </p>
            <div className="reveal-actions">
              <Link href="/redflag" className="btn-solid">Check my numbers</Link>
              <Link href="/findings" className="btn-ghost on-dark">See what we found</Link>
            </div>
            <p className="fine">Research prototype. Not medical advice, and not reviewed by a clinician.</p>
          </div>
          <Mascot className="reveal-hemi" />
        </div>
      </div>
    </section>
  );
}
