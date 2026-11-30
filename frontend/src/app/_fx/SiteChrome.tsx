"use client";

import Link from "next/link";
import { usePathname } from "next/navigation";
import { Wordmark } from "./Logo";
import Mascot from "./Mascot";

const NAV = [
  { href: "/findings", label: "Findings" },
  { href: "/blood", label: "Blood in 3D" },
  { href: "/multicancer", label: "Medicare law" },
  { href: "/screening", label: "Screenings" },
  { href: "/process", label: "How it was built" },
];

// The lab-report assessment is a full-screen app with its own sidebar, so the site header and footer stay off it.
const OWN_LAYOUT = ["/assessment"];

export function SiteHeader() {
  const path = usePathname();
  if (OWN_LAYOUT.includes(path)) return null;
  return (
    <header className="nav print:hidden">
      <Link href="/" aria-label="Oncovision home"><Wordmark /></Link>
      <nav aria-label="Site">
        {NAV.map(n => (
          <Link key={n.href} href={n.href} aria-current={path === n.href ? "page" : undefined}>{n.label}</Link>
        ))}
      </nav>
      <Link href="/redflag" className="nav-cta" aria-current={path === "/redflag" ? "page" : undefined}>Check my numbers</Link>
    </header>
  );
}

export function SiteFooter() {
  const path = usePathname();
  if (OWN_LAYOUT.includes(path)) return null;
  return (
    <footer className="foot print:hidden">
      <div className="wrap foot-grid">
        <div>
          <Wordmark />
          <p>
            Built by Palash Rakshit with an AI assistant. Findings come from public CDC surveys and are drafts, not medical advice.
            If something worries you, see a doctor.
          </p>
        </div>
        <ul>
          <li><Link href="/redflag">Blood test red flag</Link></li>
          <li><Link href="/multicancer">Multi-cancer test law</Link></li>
          <li><Link href="/screening">Screenings due</Link></li>
          <li><Link href="/navigator">Symptom navigator</Link></li>
          <li><Link href="/assessment">Lab report assessment</Link></li>
        </ul>
        <ul>
          <li><Link href="/findings">Findings</Link></li>
          <li><Link href="/blood">Blood in 3D</Link></li>
          <li><Link href="/process">How it was built</Link></li>
          <li><a href="https://github.com/palashraks-afk/OncoVision" target="_blank" rel="noreferrer">Code, papers and pass marks</a></li>
        </ul>
        <Mascot className="foot-hemi" mood="look" />
      </div>
    </footer>
  );
}
