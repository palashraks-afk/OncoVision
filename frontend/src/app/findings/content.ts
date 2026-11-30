// Every number here is from the project's pre-registered analyses of public CDC surveys. Draft, not peer reviewed.

import type { GenieCard } from "../_fx/three/genie";
import type { RoadSection } from "../_fx/three/road";

export const CARDS: GenieCard[] = [
  { kicker: "Iron red flag", big: "81%", title: "reported no anaemia treatment", body: "About 2.1 million US adults over 50 had guideline iron-deficiency anaemia in 2017 to March 2020. The survey did not ask whether they had been checked for bleeding.", bg: "#b8262f", ink: "#ffffff", accent: "#ffc9cb", art: "cells" },
  { kicker: "Lab shortcut", big: "1 in 4", title: "found by looking at cell size", body: "Checking for iron only when red cells are small found about one case in four. No rule built from the blood count could safely skip anyone.", bg: "#0b6e74", ink: "#ffffff", accent: "#a6ecdf", art: "bars" },
  { kicker: "Medicare law", big: "~12%", title: "of Medicare-age cancer deaths reached in 2029", body: "The new law pays for multi-cancer blood tests only under an age limit that rises as fast as people age. Newer survey years gave 11.4%.", bg: "#33307a", ink: "#ffffff", accent: "#c3c0ff", art: "cut" },
  { kicker: "Honest negative", big: "0 of 11", title: "routine flags passed as cancer-specific", body: "Flags from blood count, chemistry, liver, sugar, urine and inflammation tests. Several went with dying of other causes too. None passed the bar set in advance.", bg: "#fbfdfd", ink: "#08242a", accent: "#0b6e74", art: "line" },
];

export const ROAD: RoadSection[] = [
  { sky: "#0a3a63", page: "#f6fbff", ink: "#0a2238", accent: "#1f6fb2", kicker: "The report", title: "A blood count you already get", stats: [["11.2", "example haemoglobin, low"], ["86", "example cell size, normal"], ["1 in 4", "cases found by size alone"]] },
  { sky: "#0a5258", page: "#f3fcfa", ink: "#062a2e", accent: "#0f8f86", kicker: "One more number", title: "Ferritin shows stored iron", stats: [["$13.63", "Medicare pays for it"], ["45", "cut-off when anaemic"], ["18", "example result, low"]] },
  { sky: "#23306f", page: "#f7f7ff", ink: "#151a46", accent: "#4b55c4", kicker: "The guideline", title: "Find out where the iron goes", stats: [["2020", "US gut specialists' advice"], ["2", "scopes, men and after menopause"], ["13 / 12", "anaemia cut-off, men / women"]] },
  { sky: "#46216b", page: "#fbf6ff", ink: "#26103d", accent: "#7c3fb0", kicker: "Who has it", title: "Millions in one survey window", stats: [["2.1M", "US adults 50 and over"], ["81%", "report no anaemia treatment"], ["70%", "even counting any iron pill"]] },
  { sky: "#5c1b4a", page: "#fff6fb", ink: "#3a0c2c", accent: "#a83280", kicker: "Seeing a doctor", title: "Regular visits did not close it", stats: [["77%", "of regular attenders, same answer"], ["?", "scopes were not asked about"], ["1.6-2.6M", "95% range for the count"]] },
  { sky: "#5a1218", page: "#fff7f6", ink: "#33080c", accent: "#c0303a", kicker: "The limit", title: "It is not a cancer test", stats: [["1 in 16", "died of cancer within 5 years"], ["1 in 41", "without anaemia, older surveys"], ["Both", "other deaths rose too"]] },
];
