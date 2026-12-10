import { mount } from "svelte";
import App from "./App.svelte";
import "@stdlogits/ledger/ledger.css";

mount(App, { target: document.getElementById("app")! });
