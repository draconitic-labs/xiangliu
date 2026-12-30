// The model, ready to use in Node: import { identify, top } from "xiangliu";
import { readFileSync } from "node:fs";
import { Xiangliu } from "./xiangliu.js";

const file = (name) => readFileSync(new URL(name, import.meta.url));
let model;
const load = () => (model ??= new Xiangliu(JSON.parse(file("config.json")), file("model.safetensors")));
export const identify = (text, only) => load().identify(text, only);
export const top = (text, k, only) => load().top(text, k, only);
export { Xiangliu };
