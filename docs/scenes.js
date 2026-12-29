// The situations on the page. The page plays them with the server's own scheduler. build.sh uses them too.
const SCENES = {
  report: {
    name: "A long report",
    story: "Ann has sent a report of 1,645 tokens to be summed up. A moment later, Cat asks for a story, and Ben only wants to know the capital of Italy.",
    pick: "3",
    settings: { memory: 4096, batch: 64, fair: false, reuse: "own" },
    arrivals: [
      { id: "1", user: "ann", at: 0, length: 1645, most: 60, wrote: 60, asks: "sum up this report" },
      { id: "2", user: "cat", at: 0.25, length: 39, most: 150, wrote: 150, asks: "tell me a story about a cat" },
      { id: "3", user: "ben", at: 0.6, length: 37, most: 8, wrote: 8, asks: "what is the capital of Italy?" },
    ],
  },
  memory: {
    name: "No room",
    story: "The server has room for 2,048 tokens. Ann's request keeps 1,536 of them, because it may write a long answer. Cat's text doesn't fit any more. Ben's would, but Cat stands in front.",
    pick: "3",
    settings: { memory: 2048, batch: 64, fair: false, reuse: "own" },
    arrivals: [
      { id: "1", user: "ann", at: 0, length: 300, most: 1230, wrote: 420, asks: "write a long letter" },
      { id: "2", user: "cat", at: 1.2, length: 700, most: 60, wrote: 40, asks: "translate this page" },
      { id: "3", user: "ben", at: 1.8, length: 40, most: 60, wrote: 30, asks: "a name for my dog" },
    ],
  },
  azure: {
    name: "Real traffic",
    story: "Twelve requests in a row from a recording of a chat service in Azure. Look at the last one: Cat asks something short and waits for almost nine seconds. Without Ann's number 4 it would have been half of that, although number 4 was done before Cat came. It had made the line longer for everybody behind it.",
    pick: "12",
    settings: { memory: 4096, batch: 64, fair: false, reuse: "own" },
    small: "The requests are number 82 to 93 of the recording, with a quarter of the length and at about a fifth of the speed, to suit a small server. The recording doesn't say who sent them, so Ann, Ben and Cat take turns.",
    arrivals: [[0.0, 1023, 20], [0.81, 276, 98], [2.18, 268, 103], [3.63, 1022, 9], [4.31, 306, 93], [4.84, 279, 106], [6.47, 95, 25], [6.51, 283, 96], [8.57, 10, 41], [10.18, 647, 12], [10.85, 285, 94], [14.21, 31, 50]]
      .map(([at, length, wrote], i) => ({ id: String(i + 1), user: ["ann", "ben", "cat"][i % 3], at, length, most: wrote, wrote })),
  },
};
const COSTS = { base: 0.003, token: 0.0032, look: 0.0000022, ask: 0.0041 }; // seconds, measured on a computer with two processors
if (typeof module !== "undefined") module.exports = { SCENES, COSTS };
