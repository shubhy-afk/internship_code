

import sys
import time
import os

os.system("")  
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')


class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    GREEN   = "\033[92m"
    RED     = "\033[91m"
    YELLOW  = "\033[93m"
    CYAN    = "\033[96m"
    MAGENTA = "\033[95m"
    BLUE    = "\033[94m"
    WHITE   = "\033[97m"
    BG_GREEN  = "\033[42m"
    BG_RED    = "\033[41m"
    BG_YELLOW = "\033[43m"


def banner(text):
    print(f"\n{C.BOLD}{C.CYAN}{'=' * 70}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}  {text}{C.RESET}")
    print(f"{C.BOLD}{C.CYAN}{'=' * 70}{C.RESET}\n")


def print_result(result):
    if not result.was_safe:
        badge = f"{C.BG_RED}{C.WHITE}{C.BOLD} BLOCKED {C.RESET}"
    elif result.is_hit:
        badge = f"{C.BG_GREEN}{C.WHITE}{C.BOLD} CACHE HIT {C.RESET}"
    else:
        badge = f"{C.BG_YELLOW}{C.BOLD} CACHE MISS {C.RESET}"

    print(f"  {badge}")
    print(f"  {C.DIM}Similarity: {result.similarity_score:.4f}  |  Latency: {result.latency_ms:.1f}ms{C.RESET}")

    if result.matched_query:
        print(f"  {C.DIM}Matched: \"{result.matched_query[:80]}\"{C.RESET}")
    if result.llm_provider_used:
        print(f"  {C.DIM}Provider: {result.llm_provider_used}{C.RESET}")

    # Pipeline
    for step in result.pipeline_steps:
        status = step['status']
        if status in ('PASS', 'DONE', 'HIT', 'FRESH', 'CACHED'):
            clr = C.GREEN
        elif status in ('BLOCKED', 'EXPIRED'):
            clr = C.RED
        elif status == 'FALLBACK':
            clr = C.MAGENTA
        else:
            clr = C.YELLOW
        print(f"    {C.DIM}Step {step['step']}: {step['name']:20s}{C.RESET} {clr}{status:10s}{C.RESET} {C.DIM}{step['detail']}{C.RESET}")

    # Show response
    if result.response and not result.response.startswith("Query blocked"):
        print(f"\n  {C.BOLD}{C.BLUE}Response:{C.RESET}")
        for line in result.response.split('\n'):
            print(f"    {line}")
    print()


def print_stats(engine):
    stats = engine.get_stats()
    print(f"\n  {C.BOLD}{C.BLUE}Cache Statistics{C.RESET}")
    print(f"  {'=' * 40}")
    print(f"  Total Queries:   {stats['total_queries']}")
    print(f"  Cache Hits:      {C.GREEN}{stats['cache_hits']}{C.RESET}")
    print(f"  Cache Misses:    {C.YELLOW}{stats['cache_misses']}{C.RESET}")
    print(f"  Blocked:         {C.RED}{stats['blocked_queries']}{C.RESET}")
    print(f"  Hit Rate:        {C.BOLD}{stats['hit_rate']:.1f}%{C.RESET}")
    print(f"  Cache Entries:   {stats['cache_entries']}")
    print(f"  Avg Latency:     {stats['avg_latency_ms']:.1f}ms")
    print(f"  LLM Provider:    {stats['llm_provider']}")
    print()


# ======================================================================
#  MAIN DEMO
# ======================================================================

def run_demo():
    banner("Semantic Cache Middleware -- CLI Demo")

    print(f"{C.DIM}Loading embedding model...{C.RESET}")

    from cache_engine import SemanticCacheEngine
    from domain_config import get_domain_config
    from llm_providers import get_provider
    from data_loader import load_dataset, build_query_response_pairs

    # ── Select LLM provider ───────────────────────────────────────────
    provider = get_provider("auto", dataset_key="clinical")
    print(f"{C.GREEN}LLM Provider: {provider.name}{C.RESET}")



    # ── Initialize engine ─────────────────────────────────────────────
    config = get_domain_config("clinical")
    engine = SemanticCacheEngine(config, llm_provider=provider)

    print(f"{C.GREEN}Engine ready -- domain: {config.name}, threshold: {config.threshold}{C.RESET}")
    print(f"{C.DIM}Database: {engine.db.db_path}{C.RESET}")
    if engine.cache_size > 0:
        print(f"{C.GREEN}Loaded {engine.cache_size} cached entries from database{C.RESET}")
    print()

    # ── Middleware decorator demo ─────────────────────────────────────
    banner("Middleware Decorator Demo")

    print(f"  {C.BOLD}How to plug the cache into YOUR code:{C.RESET}\n")
    print(f"    {C.CYAN}from middleware import cached_action{C.RESET}")
    print()
    print(f"    {C.CYAN}@cached_action(domain=\"clinical\"){C.RESET}")
    print(f"    {C.CYAN}def ask_doctor(query: str) -> str:{C.RESET}")
    print(f"    {C.CYAN}    return ollama_client.chat(query)  # only runs on MISS{C.RESET}")
    print()
    print(f"    {C.CYAN}result = ask_doctor(\"patient with chest pain\")  # MISS -> calls GPT{C.RESET}")
    print(f"    {C.CYAN}result = ask_doctor(\"chest pain patient\")       # HIT -> from cache{C.RESET}")
    print()

    from middleware import cached_action

    call_count = 0

    @cached_action(domain="clinical")
    def my_medical_agent(query: str) -> str:
        nonlocal call_count
        call_count += 1
        # In real code, this would call GPT/Claude/etc.
        return provider.generate(query, domain="clinical")

    print(f"  {C.BOLD}Live demo with @cached_action:{C.RESET}\n")

    # First call -- MISS
    print(f"    Query 1: \"patient with headache and shortness of breath\"")
    r1 = my_medical_agent("patient with headache and shortness of breath")
    print(f"    -> {'MISS' if not r1.is_hit else 'HIT'} (LLM called: {call_count} time(s))")

    # Second call -- HIT (same query)
    print(f"    Query 2: \"patient with headache and shortness of breath\" (same)")
    r2 = my_medical_agent("patient with headache and shortness of breath")
    print(f"    -> {'MISS' if not r2.is_hit else 'HIT'} (LLM called: {call_count} time(s))")

    # Third call -- HIT (paraphrase)
    print(f"    Query 3: \"patient experiencing headache and difficulty breathing\" (paraphrase)")
    r3 = my_medical_agent("patient experiencing headache and difficulty breathing")
    print(f"    -> {'MISS' if not r3.is_hit else 'HIT'} (LLM called: {call_count} time(s))")

    print(f"\n  {C.GREEN}The function was only called {call_count} time(s) for 3 queries!{C.RESET}")
    print(f"  {C.GREEN}That's {3 - call_count} LLM call(s) saved by the cache.{C.RESET}\n")

    # ── Pre-warm with dataset ─────────────────────────────────────────
    banner("Pre-warming Cache with Clinical Dataset")

    try:
        df = load_dataset("clinical", max_rows=200)
        pairs = build_query_response_pairs(df, "clinical")
        engine.clear()
        print(f"  {C.DIM}Loading {len(pairs)} clinical records into cache...{C.RESET}")
        engine.bulk_insert(pairs, show_progress=True)
        print(f"  {C.GREEN}Cache pre-warmed with {engine.cache_size} entries{C.RESET}")
        print(f"  {C.DIM}Type any symptoms and the cache will match them!{C.RESET}\n")
    except FileNotFoundError:
        print(f"  {C.YELLOW}c.csv not found -- cache starts empty{C.RESET}\n")

    # ── Interactive REPL ──────────────────────────────────────────────
    banner("Interactive Mode -- Type Symptoms / Notes / Any Query")
    print(f"  On MISS: calls {provider.name} for a fresh response")
    print(f"  On HIT:  returns cached response instantly\n")
    print(f"  {C.BOLD}Examples:{C.RESET}")
    print(f"    {C.DIM}\"patient with headache and fever\"{C.RESET}")
    print(f"    {C.DIM}\"diabetic patient with chest pain\"{C.RESET}")
    print(f"    {C.DIM}\"what is the treatment for asthma\"{C.RESET}")
    print()
    print(f"  {C.BOLD}Commands:{C.RESET}")
    print(f"    {C.CYAN}stats{C.RESET}          -- cache statistics")
    print(f"    {C.CYAN}clear{C.RESET}          -- clear the cache")
    print(f"    {C.CYAN}warm{C.RESET}           -- re-load dataset")
    print(f"    {C.CYAN}log{C.RESET}            -- show recent log entries")
    print(f"    {C.CYAN}db{C.RESET}             -- database info (persistent storage)")
    print(f"    {C.CYAN}export{C.RESET}         -- export log to Excel (.xlsx)")
    print(f"    {C.CYAN}domain <name>{C.RESET}  -- switch domain (clinical/finance/legal/support/codegen/cybersecurity)")
    print(f"    {C.CYAN}quit{C.RESET}           -- exit")
    print()
    print(f"  {C.BOLD}{C.YELLOW}⚠ Safety validators are domain-specific!{C.RESET}")
    print(f"  {C.DIM}Each domain has its own validator that blocks different queries:{C.RESET}")
    print(f"    {C.DIM}clinical  → blocks: overdose, cardiac arrest, dangerous drug combos{C.RESET}")
    print(f"    {C.DIM}finance   → blocks: insider trading, money laundering, pump and dump{C.RESET}")
    print(f"    {C.DIM}codegen   → blocks: sql injection, reverse shell, keylogger{C.RESET}")
    print(f"    {C.DIM}Example:  type {C.CYAN}domain finance{C.DIM} then ask about \"insider trading\"{C.RESET}")
    print(f"\n  {C.DIM}All operations are logged to cache_operations.log{C.RESET}")
    print()

    current_engine = engine
    current_domain = "clinical"

    while True:
        try:
            user_input = input(f"{C.BOLD}{C.CYAN}[{current_domain}] > {C.RESET}").strip()
        except (EOFError, KeyboardInterrupt):
            print(f"\n{C.DIM}Goodbye!{C.RESET}")
            break

        if not user_input:
            continue

        if user_input.lower() == "quit":
            print(f"{C.DIM}Goodbye!{C.RESET}")
            break

        if user_input.lower() == "stats":
            print_stats(current_engine)
            continue

        if user_input.lower() == "clear":
            current_engine.clear()
            print(f"  {C.GREEN}Cache cleared{C.RESET}\n")
            continue

        if user_input.lower() == "warm":
            try:
                df = load_dataset(current_domain, max_rows=200)
                pairs = build_query_response_pairs(df, current_domain)
                current_engine.clear()
                current_engine.bulk_insert(pairs, show_progress=True)
                print(f"  {C.GREEN}Cache pre-warmed with {current_engine.cache_size} entries{C.RESET}\n")
            except Exception as e:
                print(f"  {C.RED}Error: {e}{C.RESET}\n")
            continue

        if user_input.lower() == "log":
            log_path = os.path.join(os.path.dirname(__file__), "cache_operations.log")
            try:
                with open(log_path, "r", encoding="utf-8") as f:
                    lines = f.readlines()
                tail = lines[-20:] if len(lines) > 20 else lines
                print(f"\n  {C.BOLD}{C.BLUE}Recent Log Entries{C.RESET} ({C.DIM}{log_path}{C.RESET})")
                print(f"  {'=' * 60}")
                for line in tail:
                    line = line.strip()
                    if "HIT" in line:
                        print(f"  {C.GREEN}{line}{C.RESET}")
                    elif "MISS" in line:
                        print(f"  {C.YELLOW}{line}{C.RESET}")
                    elif "BLOCKED" in line:
                        print(f"  {C.RED}{line}{C.RESET}")
                    else:
                        print(f"  {C.DIM}{line}{C.RESET}")
                print()
            except FileNotFoundError:
                print(f"  {C.YELLOW}No log file yet -- run some queries first{C.RESET}\n")
            continue

        if user_input.lower() == "db":
            db = current_engine.db
            db_size = os.path.getsize(db.db_path) if os.path.exists(db.db_path) else 0
            total_entries = db.entry_count()
            domain_entries = db.entry_count(current_engine.config.name)
            print(f"\n  {C.BOLD}{C.BLUE}Database Info{C.RESET}")
            print(f"  {'=' * 40}")
            print(f"  File:             {C.CYAN}{db.db_path}{C.RESET}")
            print(f"  File size:        {db_size / 1024:.1f} KB")
            print(f"  Total entries:    {total_entries}")
            print(f"  Domain entries:   {domain_entries} ({current_engine.config.name})")
            print(f"  In-memory cache:  {current_engine.cache_size}")
            print()
            continue

        if user_input.lower() == "export":
            try:
                path = current_engine.logger.export_to_excel()
                print(f"\n  {C.GREEN}Log exported to:{C.RESET}")
                print(f"  {C.CYAN}{path}{C.RESET}")
                print(f"  {C.DIM}Open it in Excel / Google Sheets / LibreOffice{C.RESET}\n")
            except ImportError as e:
                print(f"\n  {C.RED}{e}{C.RESET}\n")
            except Exception as e:
                print(f"\n  {C.RED}Export failed: {e}{C.RESET}\n")
            continue

        if user_input.lower().startswith("domain "):
            new_domain = user_input.split(" ", 1)[1].strip().lower()
            new_config = get_domain_config(new_domain)
            current_engine = SemanticCacheEngine(new_config, llm_provider=provider)
            current_domain = new_domain
            print(f"  {C.GREEN}Switched to {new_config.name}{C.RESET}")
            if current_engine.cache_size > 0:
                print(f"  {C.GREEN}Loaded {current_engine.cache_size} entries from database{C.RESET}\n")
            else:
                try:
                    df = load_dataset(new_domain, max_rows=200)
                    pairs = build_query_response_pairs(df, new_domain)
                    current_engine.bulk_insert(pairs, show_progress=True)
                    print(f"  {C.GREEN}Auto-warmed with {current_engine.cache_size} entries{C.RESET}\n")
                except Exception:
                    print(f"  {C.DIM}No dataset for {new_domain} -- cache starts empty{C.RESET}\n")
            continue

        # Run query through the full pipeline
        result = current_engine.query(user_input)
        print_result(result)


if __name__ == "__main__":
    run_demo()
