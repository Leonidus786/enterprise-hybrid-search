import SearchWorkspace from "./search/SearchWorkspace";

export default function Home() {
  return (
    <>
      <header className="ehs-header">
        <div className="ehs-header-inner">
          <div className="ehs-brand"><span className="ehs-brand-mark" aria-hidden="true">E</span><span>Enterprise Hybrid Search</span></div>
          <span className="ehs-local">Local demo</span>
        </div>
      </header>
      <main id="main-content"><SearchWorkspace /></main>
    </>
  );
}
