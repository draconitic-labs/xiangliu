import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { identify, top } from "../node.js";

for (const [code, text] of Object.entries(JSON.parse(readFileSync(new URL("sentences.json", import.meta.url))))) test(code, () => assert.equal(identify(text).code, code));
test("only", () => assert.equal(identify("Das ist gut.", ["nld", "deu"]).code, "deu"));
test("top", () => assert.equal(top("Das ist gut.", 3).length, 3));
