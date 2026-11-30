"use client";

import { useEffect, useRef, useSyncExternalStore, type RefObject } from "react";

const QUERY = "(prefers-reduced-motion: reduce)";

function subscribe(cb: () => void) {
  const m = window.matchMedia(QUERY);
  m.addEventListener("change", cb);
  return () => m.removeEventListener("change", cb);
}

/** True when the visitor asks their system for less motion. Every effect has a still version. */
export function useReducedMotion(): boolean {
  return useSyncExternalStore(subscribe, () => window.matchMedia(QUERY).matches, () => false);
}

/**
 * Runs `frame` on every animation frame, but only while `ref` is on screen and the tab is visible,
 * so effects never run off screen.
 */
export function useFrameWhileVisible(ref: RefObject<HTMLElement | null>, frame: (t: number) => void, enabled = true) {
  const cb = useRef(frame);
  useEffect(() => {
    cb.current = frame;
  });
  useEffect(() => {
    const el = ref.current;
    if (!el || !enabled) return;
    let raf = 0;
    let visible = false;
    const loop = (t: number) => {
      cb.current(t);
      raf = visible && !document.hidden ? requestAnimationFrame(loop) : 0;
    };
    const start = () => {
      if (!raf && visible && !document.hidden) raf = requestAnimationFrame(loop);
    };
    const io = new IntersectionObserver(([e]) => {
      visible = e.isIntersecting;
      start();
    }, { rootMargin: "80px" });
    io.observe(el);
    document.addEventListener("visibilitychange", start);
    return () => {
      io.disconnect();
      document.removeEventListener("visibilitychange", start);
      cancelAnimationFrame(raf);
    };
  }, [ref, enabled]);
}

/** How far a tall section has been scrolled through, from 0 (top reaches the viewport) to 1 (bottom leaves it). */
export function sectionProgress(el: HTMLElement): number {
  const r = el.getBoundingClientRect();
  const span = r.height - window.innerHeight;
  if (span <= 0) return 0;
  return Math.min(1, Math.max(0, -r.top / span));
}
