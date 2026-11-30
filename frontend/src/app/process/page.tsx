import type { Metadata } from "next";
import AgentBuild from "../_fx/AgentBuild";

export const metadata: Metadata = { title: "How it was built | Oncovision", description: "Who did what, what failed, and what no person has checked yet." };

export default function ProcessPage() {
  return (
    <main className="fx-page dark">
      <AgentBuild />
      <div className="page-end wrap">
        <p>Every pass mark, result and correction is in the public history.</p>
        <a href="https://github.com/palashraks-afk/OncoVision" target="_blank" rel="noreferrer" className="btn-solid">Open the code on GitHub</a>
      </div>
    </main>
  );
}
