import { describe, it, expect } from "vitest";
import { add } from "../src/solution";

describe("add", () => {
  it("adds two positive numbers", () => {
    expect(add(2, 3)).toBe(5);
  });

  it("handles negative numbers", () => {
    expect(add(-2, 3)).toBe(1);
  });

  it("handles zero", () => {
    expect(add(0, 0)).toBe(0);
  });
});