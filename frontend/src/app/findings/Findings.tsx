"use client";

import Flythrough from "../_fx/Flythrough";
import GenieStack from "../_fx/GenieStack";
import { CARDS, ROAD } from "./content";

export default function Findings() {
  return (
    <>
      <GenieStack cards={CARDS} />
      <div className="findings-bridge">
        <div className="wrap">
          <h2 className="display">Now fly through the path</h2>
          <p>From the blood count in your file to what should happen next, and where the evidence stops.</p>
        </div>
      </div>
      <Flythrough sections={ROAD} />
    </>
  );
}
