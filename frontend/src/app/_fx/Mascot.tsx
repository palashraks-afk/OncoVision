"use client";

import { useEffect, useRef } from "react";

// Hemi, a red blood cell. The eyes follow the pointer. A still, friendly face when motion is reduced.
export default function Mascot({ className, mood = "hi" }: { className?: string; mood?: "hi" | "look" }) {
  const ref = useRef<SVGSVGElement>(null);

  useEffect(() => {
    if (window.matchMedia("(prefers-reduced-motion: reduce)").matches) return;
    const move = (e: PointerEvent) => {
      const svg = ref.current;
      if (!svg) return;
      const r = svg.getBoundingClientRect();
      const dx = e.clientX - (r.left + r.width / 2);
      const dy = e.clientY - (r.top + r.height / 2);
      const d = Math.hypot(dx, dy) || 1;
      const k = Math.min(1, d / 200) * 3.2;
      svg.style.setProperty("--px", `${(dx / d) * k}px`);
      svg.style.setProperty("--py", `${(dy / d) * k}px`);
    };
    window.addEventListener("pointermove", move, { passive: true });
    return () => window.removeEventListener("pointermove", move);
  }, []);

  return (
    <svg ref={ref} viewBox="0 0 120 120" className={`hemi ${className || ""}`} role="img" aria-label="Hemi, the Oncovision mascot, a smiling red blood cell">
      <defs>
        <radialGradient id="hemi-body" cx="38%" cy="32%" r="75%">
          <stop offset="0%" stopColor="#FF9A9D" />
          <stop offset="55%" stopColor="#FF5A5F" />
          <stop offset="100%" stopColor="#B8262F" />
        </radialGradient>
        <radialGradient id="hemi-dip" cx="50%" cy="60%" r="60%">
          <stop offset="0%" stopColor="#A61F28" stopOpacity="0.55" />
          <stop offset="100%" stopColor="#A61F28" stopOpacity="0" />
        </radialGradient>
      </defs>
      <ellipse cx="60" cy="110" rx="30" ry="5" fill="#000" opacity="0.14" />
      <g className="hemi-float">
        <circle cx="60" cy="58" r="46" fill="url(#hemi-body)" />
        <ellipse cx="60" cy="60" rx="29" ry="26" fill="url(#hemi-dip)" />
        <ellipse cx="42" cy="31" rx="13" ry="7" fill="#fff" opacity="0.35" transform="rotate(-28 42 31)" />
        {[46, 74].map(x => (
          <g key={x}>
            <ellipse cx={x} cy="54" rx="8.5" ry="10" fill="#fff" />
            <circle cx={x} cy="55" r="4.6" fill="#08242A" style={{ transform: "translate(var(--px, 0), var(--py, 0))" }} />
          </g>
        ))}
        <path d={mood === "hi" ? "M47 74c7 8 19 8 26 0" : "M50 76c6 4 14 4 20 0"} stroke="#08242A" strokeWidth="4" strokeLinecap="round" fill="none" />
        {mood === "hi" && <path className="hemi-wave" d="M102 62c9-3 13-11 12-19" stroke="#B8262F" strokeWidth="7" strokeLinecap="round" fill="none" />}
      </g>
    </svg>
  );
}
