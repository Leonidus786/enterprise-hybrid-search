"use client";

import { useState } from "react";
import SearchWorkspace from "./search/SearchWorkspace";
import CompareWorkspace from "./compare/CompareWorkspace";
import AnswerWorkspace from "./answer/AnswerWorkspace";

export default function WorkspaceSwitcher() {
  const [view, setView] = useState<"search" | "compare" | "answer">("search");
  return (
    <>
      <nav className="ehs-workspace-nav" aria-label="Document workspace">
        <button type="button" aria-pressed={view === "search"} onClick={() => setView("search")}>Search</button>
        <button type="button" aria-pressed={view === "compare"} onClick={() => setView("compare")}>Compare modes</button>
        <button type="button" aria-pressed={view === "answer"} onClick={() => setView("answer")}>Ask Question</button>
      </nav>
      {view === "search" ? <SearchWorkspace /> : view === "compare" ? <CompareWorkspace /> : <AnswerWorkspace />}
    </>
  );
}
