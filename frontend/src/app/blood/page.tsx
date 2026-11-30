import type { Metadata } from "next";
import Link from "next/link";
import CellPit from "../_fx/CellPit";

export const metadata: Metadata = { title: "Blood in 3D | Oncovision", description: "Red blood cells you can push around, and what anaemia means." };

export default function BloodPage() {
  return (
    <main className="fx-page dark">
      <div className="pit">
        <CellPit />
        <div className="pit-copy">
          <h1 className="display">Meet your red cells</h1>
          <p>Push them around. Click to change their colours.</p>
        </div>
        <p className="pit-note">A drawing for play, not to scale and not a count of anyone&rsquo;s cells.</p>
      </div>
      <div className="wrap pit-facts">
        <div>
          <h2 className="display">What they carry</h2>
          <p>Red cells carry haemoglobin, which carries oxygen. Anaemia means there is too little of it: under 13 g/dL for men or 12 g/dL for women.</p>
        </div>
        <div>
          <h2 className="display">Why iron matters</h2>
          <p>The body needs iron to make haemoglobin. When anaemia comes with low stored iron, one possible reason is slow blood loss. Most causes are not cancer. Some are.</p>
        </div>
        <div>
          <h2 className="display">What size tells you</h2>
          <p>Low iron can make red cells small, but often it has not yet. In adults over 50 with this result, about three in four had normal-sized cells.</p>
        </div>
      </div>
      <div className="page-end wrap">
        <Link href="/redflag" className="btn-solid">Check my numbers</Link>
      </div>
    </main>
  );
}
