"use client";

import { useState } from "react";
import SearchWorkspace from "./search/SearchWorkspace";
import CompareWorkspace from "./compare/CompareWorkspace";

export default function WorkspaceSwitcher() {
  const [view, setView] = useState<"search" | "compare">("search");
  return (
    <>
      <nav className="ehs-workspace-nav" aria-label="Retrieval workspace">
        <button type="button" aria-pressed={view === "search"} onClick={() => setView("search")}>Search</button>
        <button type="button" aria-pressed={view === "compare"} onClick={() => setView("compare")}>Compare modes</button>
      </nav>
      {view === "search" ? <SearchWorkspace /> : <CompareWorkspace />}
    </>
  );
}
