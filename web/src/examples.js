// Example inputs for the demo. The YouTube lecture is our development lecture (MIT 6.006,
// Lecture 1, manual captions). The short transcript was written by us for this demo.

export const EXAMPLE_YOUTUBE = {
  url: "https://www.youtube.com/watch?v=HtSuA80QTyo",
  label: "MIT 6.006 Lecture 1: peak finding",
  questions: [
    "What is the prerequisite for this class?",
    "What is the straightforward two dimensional peak finding algorithm called?",
    "What is the worst case complexity of the Greedy Ascent algorithm?",
    "When is the first quiz?",
  ],
};

export const EXAMPLE_TEXT = {
  label: "Short sample transcript: binary search",
  text: `Today we are going to talk about binary search, which is one of the most useful ideas in this course. Suppose you have a sorted list of a million numbers and you want to know whether the number 42 is in it. The naive approach is linear search, where you look at every element from left to right. In the worst case that takes a million steps. Binary search does much better. You look at the middle element first. If the middle element is bigger than 42, you know the answer can only be in the left half, so you throw away the right half. If it is smaller, you throw away the left half. Each step cuts the list in half, so after about twenty steps you are done, because two to the power twenty is roughly a million. That is why we say binary search runs in logarithmic time. The one requirement is that the list must already be sorted. If the list is not sorted, binary search gives wrong answers, and you have to sort it first, which costs n log n time.`,
  questions: [
    "How many steps does binary search need for a million numbers?",
    "What is the requirement for binary search?",
    "Who invented binary search?",
  ],
};
