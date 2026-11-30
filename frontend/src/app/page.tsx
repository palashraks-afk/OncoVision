import Link from "next/link";
import Carousel from "./_fx/Carousel";
import Reveal from "./_fx/Reveal";

export default function Home() {
  return (
    <main className="fx-page">
      <Reveal />

      <section className="home-ring" aria-labelledby="ring-title">
        <div className="wrap">
          <h2 id="ring-title" className="display">Where do you want to start?</h2>
          <p>Drag the ring, or use the arrows.</p>
        </div>
        <Carousel />
      </section>

      <section className="home-three">
        <div className="wrap home-three-grid">
          <Link href="/redflag">
            <b className="display">Check</b>
            <span>Three numbers from a blood report, read against one published guideline. Nothing you type leaves the page.</span>
          </Link>
          <Link href="/findings">
            <b className="display">Understand</b>
            <span>What public US surveys show, including the results that did not hold up.</span>
          </Link>
          <Link href="/process">
            <b className="display">Question it</b>
            <span>How the work was done, what an AI did, and what no person has checked yet.</span>
          </Link>
        </div>
      </section>
    </main>
  );
}
