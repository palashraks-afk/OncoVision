// The Oncovision mark: a ring (the "O", a lens, a cell) around one drop of blood, and a flag on the ring
// at two o'clock, the way a lab report flags the one value that needs a look. Reads clearly at 16px.
// The same shapes are in app/icon.svg for the browser tab.

export function LogoMark({ className, ring = "currentColor", drop = "var(--flag-brand)" }: { className?: string; ring?: string; drop?: string }) {
  return (
    <svg viewBox="0 0 64 64" className={className} aria-hidden="true" fill="none">
      <path d="M50.6 20.2A22 22 0 1 1 41.9 12.4" stroke={ring} strokeWidth="7" strokeLinecap="round" />
      <circle cx="49.2" cy="13.6" r="5.4" style={{ fill: drop }} />
      <path d="M32 19.5c5.6 7 9.2 11.6 9.2 16.2a9.2 9.2 0 1 1-18.4 0c0-4.600 3.6-9.200 9.2-16.200Z" style={{ fill: drop }} />
      <path d="M27.4 36.2c.2 2.7 1.9 4.6 4.4 5.2" stroke="#fff" strokeWidth="2.4" strokeLinecap="round" opacity="0.75" />
    </svg>
  );
}

export function Wordmark({ className }: { className?: string }) {
  return (
    <span className={`inline-flex items-center gap-2 ${className || ""}`}>
      <LogoMark className="w-7 h-7" />
      <span className="display text-lg tracking-tight">oncovision</span>
    </span>
  );
}
