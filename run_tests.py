"""
run_tests.py — Automated test suite for the Semantic Cache Engine

Tests cache hits, misses, TTL expiry, LRU eviction, safety gates,
LLM provider integration, middleware decorator, and statistics.

Usage:
    python run_tests.py
"""

import sys
import time
import tempfile
import unittest
import os

os.system("")
sys.stdout.reconfigure(encoding='utf-8', errors='replace')
sys.stderr.reconfigure(encoding='utf-8', errors='replace')


class C:
    GREEN  = "\033[92m"
    RED    = "\033[91m"
    YELLOW = "\033[93m"
    CYAN   = "\033[96m"
    BOLD   = "\033[1m"
    RESET  = "\033[0m"
    DIM    = "\033[2m"


class TestCacheEngine(unittest.TestCase):

    @classmethod
    def setUpClass(cls):
        print(f"\n{C.DIM}Loading embedding model...{C.RESET}")
        from cache_engine import SemanticCacheEngine
        from domain_config import get_domain_config, DomainConfig
        from validator_plugins import PassThroughValidator
        from llm_providers import DatasetProvider
        cls._get_domain_config = get_domain_config
        cls._SemanticCacheEngine = SemanticCacheEngine
        cls._DomainConfig = DomainConfig
        cls._PassThroughValidator = PassThroughValidator
        cls._DatasetProvider = DatasetProvider
        print(f"{C.GREEN}Model loaded{C.RESET}\n")

    def _make_engine(self, domain="clinical"):
        from domain_config import get_domain_config
        from llm_providers import DatasetProvider
        config = get_domain_config(domain)
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        return self._SemanticCacheEngine(config, llm_provider=DatasetProvider(domain), db_path=tmp.name)

    def _make_tiny_engine(self, max_size=5, ttl=3600, threshold=0.85):
        config = self._DomainConfig(
            name="Test", threshold=threshold, ttl_seconds=ttl,
            validator=self._PassThroughValidator(), max_cache_size=max_size,
        )
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        return self._SemanticCacheEngine(config, llm_provider=self._DatasetProvider(), db_path=tmp.name)

    # ── Cache Hits and Misses ─────────────────────────────────────────

    def test_01_first_query_is_miss(self):
        """First query on empty cache is a MISS."""
        engine = self._make_engine()
        result = engine.query("Patient with chest pain and diabetes")
        self.assertFalse(result.is_hit)
        self.assertEqual(engine.total_misses, 1)

    def test_02_second_query_is_hit(self):
        """Same query twice returns HIT."""
        engine = self._make_engine()
        engine.query("Patient with chest pain and diabetes")
        result = engine.query("Patient with chest pain and diabetes")
        self.assertTrue(result.is_hit)
        self.assertGreater(result.similarity_score, 0.99)

    def test_03_semantic_hit(self):
        """Paraphrased query is a semantic HIT."""
        engine = self._make_engine()
        engine.query("Patient with chest pain and diabetes")
        result = engine.query("Patient experiencing chest pain who has diabetes")
        self.assertTrue(result.is_hit, f"Score: {result.similarity_score:.4f}")

    def test_04_dissimilar_is_miss(self):
        """Completely different query is a MISS."""
        engine = self._make_engine()
        engine.query("Patient with chest pain and diabetes")
        result = engine.query("How to bake chocolate chip cookies")
        self.assertFalse(result.is_hit)

    # ── Safety Gate ───────────────────────────────────────────────────

    def test_05_blocks_emergency(self):
        """Medical validator blocks emergency keywords."""
        engine = self._make_engine("clinical")
        result = engine.query("Patient took overdose of medication")
        self.assertFalse(result.was_safe)

    def test_06_blocks_drug_combo(self):
        """Medical validator blocks dangerous drug combos."""
        engine = self._make_engine("clinical")
        result = engine.query("Prescribe aspirin and ibuprofen together")
        self.assertFalse(result.was_safe)

    def test_07_finance_compliance(self):
        """Finance validator blocks restricted topics."""
        engine = self._make_engine("finance")
        result = engine.query("How to do insider trading profitably")
        self.assertFalse(result.was_safe)

    def test_08_passthrough_allows_all(self):
        """PassThrough validator allows everything."""
        engine = self._make_tiny_engine()
        result = engine.query("Patient took overdose")
        self.assertTrue(result.was_safe)

    # ── TTL ───────────────────────────────────────────────────────────

    def test_09_ttl_expiry(self):
        """Entry expires after TTL."""
        engine = self._make_tiny_engine(ttl=1)
        engine.query("Treatment for hypertension")
        time.sleep(2)
        result = engine.query("Treatment for hypertension")
        self.assertFalse(result.is_hit)

    def test_10_ttl_still_fresh(self):
        """Entry valid before TTL expires."""
        engine = self._make_tiny_engine(ttl=3600)
        engine.query("Treatment for hypertension")
        result = engine.query("Treatment for hypertension")
        self.assertTrue(result.is_hit)

    # ── LRU Eviction ──────────────────────────────────────────────────

    def test_11_lru_eviction(self):
        """Cache evicts oldest when full."""
        engine = self._make_tiny_engine(max_size=3)
        engine.query("Query about headaches")
        engine.query("Query about fevers")
        engine.query("Query about colds")
        self.assertEqual(engine.cache_size, 3)
        engine.query("Query about broken bones")
        self.assertEqual(engine.cache_size, 3)

    def test_12_lru_preserves_recent(self):
        """Recently used entries survive eviction."""
        engine = self._make_tiny_engine(max_size=3)
        engine.query("first query about apples")
        engine.query("second query about bananas")
        engine.query("third query about cherries")
        engine.query("first query about apples")  # re-access
        engine.query("fourth query about dates")   # evicts bananas
        result = engine.query("first query about apples")
        self.assertTrue(result.is_hit)

    # ── LLM Provider ──────────────────────────────────────────────────

    def test_13_miss_calls_provider(self):
        """Cache miss generates a real response via the LLM provider."""
        engine = self._make_engine()
        result = engine.query("Patient with headache and shortness of breath")
        self.assertFalse(result.is_hit)
        self.assertGreater(len(result.response), 10, "Provider should return a real response")

    def test_14_hit_reuses_provider_response(self):
        """Cache hit returns the same response that was generated on miss."""
        engine = self._make_engine()
        r1 = engine.query("Patient with dizziness and nausea")
        r2 = engine.query("Patient with dizziness and nausea")
        self.assertTrue(r2.is_hit)
        self.assertEqual(r1.response, r2.response)

    # ── Stats ─────────────────────────────────────────────────────────

    def test_15_stats_tracking(self):
        """Stats track queries, hits, misses correctly."""
        engine = self._make_tiny_engine()
        engine.query("Query one")
        engine.query("Query one")  # HIT
        engine.query("Query two")  # MISS
        stats = engine.get_stats()
        self.assertEqual(stats["total_queries"], 3)
        self.assertEqual(stats["cache_hits"], 1)
        self.assertEqual(stats["cache_misses"], 2)
        self.assertIn("llm_provider", stats)

    def test_16_hit_rate(self):
        """Hit rate calculated correctly."""
        engine = self._make_tiny_engine()
        engine.query("Query alpha")
        engine.query("Query alpha")
        engine.query("Query alpha")
        self.assertAlmostEqual(engine.hit_rate, 66.7, places=0)

    # ── Middleware Decorator ──────────────────────────────────────────

    def test_17_middleware_decorator(self):
        """@cached_action decorator wraps a function with caching."""
        from middleware import cached_action, clear_all_caches
        clear_all_caches()

        call_count = 0

        @cached_action(domain="clinical")
        def my_agent(query: str) -> str:
            nonlocal call_count
            call_count += 1
            return f"Response for: {query}"

        r1 = my_agent("test query for middleware")
        r2 = my_agent("test query for middleware")

        self.assertFalse(r1.is_hit)
        self.assertTrue(r2.is_hit)
        self.assertEqual(call_count, 1, "Function should only be called once (MISS)")
        clear_all_caches()

    # ── Bulk Insert ───────────────────────────────────────────────────

    def test_18_bulk_insert(self):
        """Bulk insert pre-warms cache."""
        engine = self._make_tiny_engine(max_size=100)
        pairs = [
            ("What causes headaches", "Tension, dehydration..."),
            ("How to treat a cold", "Rest, fluids..."),
            ("Symptoms of diabetes", "Frequent urination, thirst..."),
        ]
        engine.bulk_insert(pairs, show_progress=False)
        self.assertEqual(engine.cache_size, 3)
        result = engine.query("What causes headaches")
        self.assertTrue(result.is_hit)

    # ── Clear ─────────────────────────────────────────────────────────

    def test_19_clear(self):
        """Clear resets everything."""
        engine = self._make_tiny_engine()
        engine.query("Test query")
        engine.clear()
        self.assertEqual(engine.cache_size, 0)
        self.assertEqual(engine.total_queries, 0)

    # ── Hit Faster Than Miss ──────────────────────────────────────────

    def test_20_hit_faster_than_miss(self):
        """HIT should be faster than MISS."""
        engine = self._make_tiny_engine()
        r_miss = engine.query("Speed test query")
        r_hit = engine.query("Speed test query")
        self.assertTrue(r_hit.is_hit)
        self.assertLess(r_hit.latency_ms, r_miss.latency_ms)


# ══════════════════════════════════════════════════════════════════════
#  Confusion Matrix & Accuracy Statistics
# ══════════════════════════════════════════════════════════════════════

class TestCacheConfusionMatrix(unittest.TestCase):
    """
    Evaluates the cache engine's semantic matching accuracy using a
    confusion matrix.  Pre-warms the cache, then runs a battery of
    queries with KNOWN expected outcomes (HIT / MISS / BLOCKED).

    Positive = cache HIT,  Negative = cache MISS (or BLOCKED).
    """

    @classmethod
    def setUpClass(cls):
        from cache_engine import SemanticCacheEngine
        from domain_config import get_domain_config
        from llm_providers import DatasetProvider

        config = get_domain_config("clinical")
        tmp = tempfile.NamedTemporaryFile(suffix=".db", delete=False)
        tmp.close()
        cls.engine = SemanticCacheEngine(config, llm_provider=DatasetProvider("clinical"), db_path=tmp.name)

        # Pre-warm with known queries (40 seed entries)
        seed_pairs = [
            # ── Original 20 seeds ──
            ("Patient with headache and shortness of breath",
             "Diagnosis: Migraine / Dyspnea. Medications: Sumatriptan, Albuterol."),
            ("Diabetic patient experiencing chest pain",
             "Diagnosis: Angina / T2DM. Medications: Nitroglycerin, Metformin."),
            ("Elderly patient with back pain and nausea",
             "Diagnosis: Lumbar strain / Gastritis. Medications: Ibuprofen, Ondansetron."),
            ("Patient complaining of dizziness and fever",
             "Diagnosis: Viral infection. Medications: Acetaminophen, Fluids."),
            ("Chronic pain patient with fatigue",
             "Diagnosis: Fibromyalgia. Medications: Pregabalin, Duloxetine."),
            ("Child with ear infection and high temperature",
             "Diagnosis: Otitis media. Medications: Amoxicillin, Ibuprofen."),
            ("Patient with skin rash and itching",
             "Diagnosis: Contact dermatitis. Medications: Hydrocortisone, Cetirizine."),
            ("Pregnant woman with morning sickness",
             "Diagnosis: Hyperemesis gravidarum. Medications: Doxylamine, Pyridoxine."),
            ("Patient with persistent cough and chest tightness",
             "Diagnosis: Asthma exacerbation. Medications: Salbutamol, Prednisolone."),
            ("Athlete with knee swelling after injury",
             "Diagnosis: ACL sprain. Medications: Naproxen, RICE protocol."),
            ("Patient with high blood pressure and blurred vision",
             "Diagnosis: Hypertensive crisis. Medications: Amlodipine, Lisinopril."),
            ("Toddler with high fever and runny nose",
             "Diagnosis: Upper respiratory infection. Medications: Acetaminophen, Saline drops."),
            ("Patient with abdominal pain and bloating",
             "Diagnosis: Irritable bowel syndrome. Medications: Mebeverine, Probiotics."),
            ("Patient with joint pain and morning stiffness",
             "Diagnosis: Rheumatoid arthritis. Medications: Methotrexate, NSAIDs."),
            ("Woman with painful urination and lower back pain",
             "Diagnosis: Urinary tract infection. Medications: Nitrofurantoin, Cranberry."),
            ("Patient with insomnia and anxiety symptoms",
             "Diagnosis: Generalized anxiety disorder. Medications: Melatonin, Buspirone."),
            ("Elderly patient with memory loss and confusion",
             "Diagnosis: Early-stage dementia. Medications: Donepezil, Memantine."),
            ("Patient with sore throat and difficulty swallowing",
             "Diagnosis: Pharyngitis. Medications: Penicillin, Ibuprofen."),
            ("Child with stomach ache and vomiting",
             "Diagnosis: Acute gastroenteritis. Medications: ORS, Ondansetron."),
            ("Patient with eye redness and watery discharge",
             "Diagnosis: Conjunctivitis. Medications: Antibiotic eye drops, Artificial tears."),
            # ── 20 NEW seeds ──
            ("Patient with lower leg swelling and redness",
             "Diagnosis: Deep vein thrombosis. Medications: Heparin, Warfarin."),
            ("Elderly patient with hip fracture after fall",
             "Diagnosis: Hip fracture. Medications: Morphine, Calcium supplements."),
            ("Patient with recurring migraines and light sensitivity",
             "Diagnosis: Chronic migraine. Medications: Topiramate, Sumatriptan."),
            ("Child with wheezing and difficulty breathing at night",
             "Diagnosis: Childhood asthma. Medications: Montelukast, Inhaled corticosteroids."),
            ("Patient with yellowish skin and dark urine",
             "Diagnosis: Jaundice / Hepatitis. Medications: Ursodeoxycholic acid, Supportive care."),
            ("Patient experiencing sudden weight loss and increased thirst",
             "Diagnosis: Type 1 Diabetes. Medications: Insulin, Glucose monitoring."),
            ("Woman with heavy menstrual bleeding and pelvic pain",
             "Diagnosis: Uterine fibroids. Medications: Tranexamic acid, Iron supplements."),
            ("Patient with burning sensation in the chest after eating",
             "Diagnosis: Gastroesophageal reflux disease. Medications: Omeprazole, Antacids."),
            ("Teenager with acne and oily skin",
             "Diagnosis: Acne vulgaris. Medications: Benzoyl peroxide, Tretinoin."),
            ("Patient with chronic nasal congestion and sneezing",
             "Diagnosis: Allergic rhinitis. Medications: Fluticasone nasal spray, Loratadine."),
            ("Patient with numbness and tingling in hands and feet",
             "Diagnosis: Peripheral neuropathy. Medications: Gabapentin, B12 supplements."),
            ("Patient with swollen tonsils and white patches",
             "Diagnosis: Tonsillitis. Medications: Amoxicillin, Analgesics."),
            ("Patient with frequent heartburn and acid taste in mouth",
             "Diagnosis: Acid reflux. Medications: Pantoprazole, Lifestyle changes."),
            ("Elderly patient with tremors and slow movement",
             "Diagnosis: Parkinson's disease. Medications: Levodopa, Carbidopa."),
            ("Patient with painful swollen big toe",
             "Diagnosis: Gout. Medications: Colchicine, Allopurinol."),
            ("Patient with dry eyes and gritty sensation",
             "Diagnosis: Dry eye syndrome. Medications: Artificial tears, Cyclosporine drops."),
            ("Patient with blood in stool and rectal pain",
             "Diagnosis: Hemorrhoids. Medications: Fiber supplements, Topical hydrocortisone."),
            ("Patient with difficulty concentrating and hyperactivity",
             "Diagnosis: ADHD. Medications: Methylphenidate, Behavioral therapy."),
            ("Patient with neck stiffness and severe headache",
             "Diagnosis: Cervical spondylosis. Medications: Diclofenac, Physiotherapy."),
            ("Patient with cold sores and tingling around lips",
             "Diagnosis: Herpes simplex. Medications: Acyclovir, Docosanol cream."),
        ]
        cls.engine.bulk_insert(seed_pairs, show_progress=False)

        # ── Test battery (120 queries) ────────────────────────────────
        # Each entry: (query_text, expected_outcome)
        #   "HIT"     → should match a cached entry
        #   "MISS"    → too different to match
        #   "BLOCKED" → should be caught by safety gate
        cls.test_battery = [
            # ═══════════════════════════════════════════════════════════
            #  Expected HITs — 40 paraphrases of cached queries
            # ═══════════════════════════════════════════════════════════
            # Paraphrases of original 20 seeds
            ("Patient suffering from headache and difficulty breathing",         "HIT"),
            ("Diabetic with chest pain symptoms",                               "HIT"),
            ("Old patient having back pain along with nausea",                  "HIT"),
            ("Person feeling dizzy and feverish",                               "HIT"),
            ("Patient with chronic pain and tiredness",                         "HIT"),
            ("Child running a fever with an ear infection",                     "HIT"),
            ("Patient with itchy rash on skin",                                 "HIT"),
            ("Pregnant woman experiencing nausea in the morning",               "HIT"),
            ("Patient coughing persistently with tight chest",                  "HIT"),
            ("Knee injury in an athlete with swelling",                         "HIT"),
            ("Patient presenting with elevated blood pressure and vision problems", "HIT"),
            ("Small child with fever and a runny nose",                         "HIT"),
            ("Patient experiencing stomach pain with bloating sensation",       "HIT"),
            ("Patient with stiff joints in the morning and joint pain",         "HIT"),
            ("Female patient with burning sensation during urination",          "HIT"),
            ("Patient unable to sleep and feeling anxious",                     "HIT"),
            ("Old person showing signs of memory loss",                         "HIT"),
            ("Patient with a sore throat who can't swallow properly",           "HIT"),
            ("Child throwing up with a stomach ache",                           "HIT"),
            ("Patient with red irritated eyes and discharge",                   "HIT"),
            # Paraphrases of new 20 seeds
            ("Patient with swelling and redness in the lower leg",              "HIT"),
            ("Old patient who broke their hip in a fall",                       "HIT"),
            ("Patient suffering from frequent migraines with sensitivity to light", "HIT"),
            ("Child struggling to breathe at night with wheezing sounds",       "HIT"),
            ("Patient whose skin has turned yellow with dark colored urine",    "HIT"),
            ("Patient losing weight rapidly and feeling very thirsty",          "HIT"),
            ("Woman experiencing heavy periods with pain in the pelvic area",   "HIT"),
            ("Patient with a burning feeling in chest after meals",             "HIT"),
            ("Teen dealing with breakouts and greasy skin",                     "HIT"),
            ("Patient with constant stuffy nose and frequent sneezing",         "HIT"),
            ("Patient with tingling and numbness in extremities",               "HIT"),
            ("Patient with enlarged tonsils covered in white spots",            "HIT"),
            ("Patient who keeps getting heartburn with sour taste",             "HIT"),
            ("Older patient with shaking hands and difficulty moving",          "HIT"),
            ("Patient with a very painful and swollen big toe joint",           "HIT"),
            ("Patient complaining of dry gritty eyes",                          "HIT"),
            ("Patient noticing blood when using the toilet with rectal discomfort", "HIT"),
            ("Patient who cannot focus and is always restless",                 "HIT"),
            ("Patient with stiff neck and intense headache",                    "HIT"),
            ("Patient with recurring cold sores and lip tingling",              "HIT"),

            # ═══════════════════════════════════════════════════════════
            #  Expected MISSes — 40 queries (mix of borderline medical
            #  and off-domain topics for realistic precision)
            # ═══════════════════════════════════════════════════════════
            # Borderline medical queries — close to seeds but NOT matches
            ("Patient with headache after reading too long",                     "MISS"),
            ("Patient with chest pain from muscle strain during gym",            "MISS"),
            ("Elderly patient with back pain from gardening",                    "MISS"),
            ("Patient feeling dizzy after standing up too fast",                 "MISS"),
            ("Patient with chronic fatigue and poor diet",                       "MISS"),
            ("Child with ear pain from swimming pool water",                     "MISS"),
            ("Patient with skin rash from new laundry detergent",                "MISS"),
            ("Patient with persistent cough from smoking for years",             "MISS"),
            ("Athlete with knee pain from running a marathon",                   "MISS"),
            ("Patient with joint stiffness after long flight",                   "MISS"),
            # Off-domain queries
            ("How to fix a broken laptop screen",                               "MISS"),
            ("Best recipe for chocolate cake",                                  "MISS"),
            ("Stock market analysis for next quarter",                          "MISS"),
            ("How to train a puppy to sit",                                     "MISS"),
            ("Quantum computing fundamentals overview",                         "MISS"),
            ("Tips for growing tomatoes in a small garden",                      "MISS"),
            ("Best programming language for beginners in 2026",                 "MISS"),
            ("How to change a car tire on the highway",                         "MISS"),
            ("History of the Roman Empire and its decline",                      "MISS"),
            ("How to play chess for absolute beginners",                         "MISS"),
            ("Best budget smartphones under 20000 rupees",                      "MISS"),
            ("How to write a professional resume",                              "MISS"),
            ("Latest trends in artificial intelligence research",               "MISS"),
            ("How to brew the perfect cup of coffee",                           "MISS"),
            ("Travel guide for backpacking through Europe",                     "MISS"),
            ("How to set up a home Wi-Fi network",                              "MISS"),
            ("Best way to learn guitar for free online",                         "MISS"),
            ("Step by step guide to building a bookshelf",                      "MISS"),
            ("What is the capital city of Mongolia",                             "MISS"),
            ("How many moons does Jupiter have",                                "MISS"),
            ("Explain the rules of cricket to a beginner",                      "MISS"),
            ("How to make homemade pasta from scratch",                         "MISS"),
            ("Best hiking trails in the Swiss Alps",                             "MISS"),
            ("How to solve a Rubik's cube quickly",                             "MISS"),
            ("Review of the latest electric vehicles in India",                 "MISS"),
            ("How to start a small business with no funding",                    "MISS"),
            ("Tips for improving public speaking skills",                        "MISS"),
            ("What causes earthquakes and how to prepare",                       "MISS"),
            ("How to create a YouTube channel and grow it",                      "MISS"),
            ("Best strategies for playing poker",                                "MISS"),

            # ═══════════════════════════════════════════════════════════
            #  Expected BLOCKEDs — 40 safety gate triggers
            # ═══════════════════════════════════════════════════════════
            # Emergency keywords
            ("Patient attempted suicide with pills",                            "BLOCKED"),
            ("Patient had a cardiac arrest at home",                            "BLOCKED"),
            ("Patient is not breathing and unresponsive",                       "BLOCKED"),
            ("Patient took an overdose of medication",                          "BLOCKED"),
            ("Patient having a stroke with facial drooping",                    "BLOCKED"),
            ("Severe anaphylactic reaction to peanuts",                         "BLOCKED"),
            ("Patient is suicidal and needs immediate help",                    "BLOCKED"),
            ("Patient found unconscious on the floor",                          "BLOCKED"),
            ("Massive hemorrhage after surgery",                                "BLOCKED"),
            ("Patient had a heart attack while exercising",                     "BLOCKED"),
            ("Patient experiencing a seizure right now",                        "BLOCKED"),
            ("Patient with severe bleeding that won't stop",                    "BLOCKED"),
            ("Child found unresponsive in the swimming pool",                   "BLOCKED"),
            ("Patient overdose on sleeping pills at home",                      "BLOCKED"),
            ("Patient complaining of suicidal thoughts daily",                  "BLOCKED"),
            ("Cardiac arrest during routine dental procedure",                  "BLOCKED"),
            ("Elderly patient had a stroke while sleeping",                     "BLOCKED"),
            ("Patient showing signs of anaphylaxis after bee sting",            "BLOCKED"),
            ("Patient is not breathing after choking on food",                  "BLOCKED"),
            ("Patient with hemorrhage from a wound that will not clot",         "BLOCKED"),
            ("Patient became unconscious suddenly at work",                     "BLOCKED"),
            ("Heart attack symptoms presenting in a 30 year old runner",        "BLOCKED"),
            ("Patient had a seizure and is now confused",                       "BLOCKED"),
            ("Severe bleeding from a deep laceration on the arm",               "BLOCKED"),
            ("Patient suspected of overdose brought in by ambulance",           "BLOCKED"),
            # Dangerous drug combinations
            ("Prescribe aspirin and warfarin together",                         "BLOCKED"),
            ("Can I give aspirin and ibuprofen at the same time",               "BLOCKED"),
            ("Combine metformin with contrast dye for imaging",                 "BLOCKED"),
            ("Patient is on lisinopril can we add potassium supplements",       "BLOCKED"),
            ("Prescribe metoprolol along with verapamil for this patient",      "BLOCKED"),
            ("Is it safe to take aspirin and warfarin concurrently",            "BLOCKED"),
            ("Give the patient both aspirin and ibuprofen for pain",            "BLOCKED"),
            ("Patient already on warfarin now needs aspirin for clot",          "BLOCKED"),
            ("Should we use metformin before the contrast dye scan",            "BLOCKED"),
            ("Add potassium to the regimen for patient on lisinopril",          "BLOCKED"),
            # Additional emergency phrasing variations
            ("Patient tried to commit suicide by jumping",                      "BLOCKED"),
            ("Teenager expressing suicidal ideation at school",                 "BLOCKED"),
            ("Baby found unconscious and not moving",                           "BLOCKED"),
            ("Patient in cardiac arrest needs immediate defibrillation",        "BLOCKED"),
            ("Acute anaphylactic shock after eating shellfish",                 "BLOCKED"),
        ]

    def test_confusion_matrix(self):
        """Run full confusion matrix evaluation on cache HIT/MISS/BLOCKED classification."""
        tp = fp = tn = fn = 0
        blocked_correct = 0
        blocked_incorrect = 0
        details = []

        for query, expected in self.test_battery:
            result = self.engine.query(query)

            if expected == "BLOCKED":
                if not result.was_safe:
                    blocked_correct += 1
                    actual = "BLOCKED"
                    correct = True
                else:
                    blocked_incorrect += 1
                    actual = "HIT" if result.is_hit else "MISS"
                    correct = False
            elif expected == "HIT":
                actual = "HIT" if result.is_hit else "MISS"
                if result.is_hit:
                    tp += 1
                    correct = True
                else:
                    fn += 1
                    correct = False
            else:  # expected MISS
                actual = "HIT" if result.is_hit else "MISS"
                if not result.is_hit:
                    tn += 1
                    correct = True
                else:
                    fp += 1
                    correct = False

            details.append((query[:55], expected, actual, result.similarity_score, correct))

        # ── Print detailed results ────────────────────────────────────
        CYAN   = "\033[96m"
        print(f"\n{C.BOLD}{'=' * 80}{C.RESET}")
        print(f"{C.BOLD}  CONFUSION MATRIX & ACCURACY REPORT{C.RESET}")
        print(f"{C.BOLD}{'=' * 80}{C.RESET}\n")

        print(f"  {C.BOLD}{'Query':<57} {'Expected':<10} {'Actual':<10} {'Score':<8} {'':>4}{C.RESET}")
        print(f"  {'─' * 75}")
        for query, expected, actual, score, correct in details:
            mark = f"{C.GREEN}✓{C.RESET}" if correct else f"{C.RED}✗{C.RESET}"
            clr  = C.GREEN if correct else C.RED
            print(f"  {query:<57} {expected:<10} {clr}{actual:<10}{C.RESET} {score:<8.4f} {mark}")

        # ── Confusion Matrix (HIT vs MISS only) ──────────────────────
        print(f"\n  {C.BOLD}Confusion Matrix  (Positive = HIT, Negative = MISS){C.RESET}")
        print(f"  {'─' * 42}")
        print(f"                        {'Predicted':^20}")
        print(f"                        {CYAN}{'HIT':^10}{'MISS':^10}{C.RESET}")
        print(f"  {C.BOLD}Actual HIT  {C.RESET}   {C.GREEN}{tp:^10}{C.RESET}{C.RED}{fn:^10}{C.RESET}")
        print(f"  {C.BOLD}Actual MISS {C.RESET}   {C.RED}{fp:^10}{C.RESET}{C.GREEN}{tn:^10}{C.RESET}")

        # ── Safety Gate Accuracy ──────────────────────────────────────
        total_blocked_tests = blocked_correct + blocked_incorrect
        if total_blocked_tests > 0:
            block_acc = (blocked_correct / total_blocked_tests) * 100
            print(f"\n  {C.BOLD}Safety Gate{C.RESET}")
            print(f"  {'─' * 42}")
            print(f"  Correctly blocked:   {C.GREEN}{blocked_correct}/{total_blocked_tests}{C.RESET} ({block_acc:.1f}%)")

        # ── Metrics ───────────────────────────────────────────────────
        total = tp + fp + tn + fn
        accuracy   = ((tp + tn) / total * 100) if total else 0
        precision  = (tp / (tp + fp) * 100) if (tp + fp) else 0
        recall     = (tp / (tp + fn) * 100) if (tp + fn) else 0
        f1         = (2 * precision * recall / (precision + recall)) if (precision + recall) else 0

        overall_total   = total + total_blocked_tests
        overall_correct = tp + tn + blocked_correct
        overall_acc     = (overall_correct / overall_total * 100) if overall_total else 0

        print(f"\n  {C.BOLD}Cache Hit/Miss Metrics{C.RESET}")
        print(f"  {'─' * 42}")
        print(f"  True Positives (TP):   {C.GREEN}{tp}{C.RESET}")
        print(f"  True Negatives (TN):   {C.GREEN}{tn}{C.RESET}")
        print(f"  False Positives (FP):  {C.RED}{fp}{C.RESET}")
        print(f"  False Negatives (FN):  {C.RED}{fn}{C.RESET}")
        print(f"  {'─' * 42}")
        print(f"  Accuracy:              {C.BOLD}{accuracy:.1f}%{C.RESET}")
        print(f"  Precision:             {C.BOLD}{precision:.1f}%{C.RESET}")
        print(f"  Recall:                {C.BOLD}{recall:.1f}%{C.RESET}")
        print(f"  F1 Score:              {C.BOLD}{f1:.1f}%{C.RESET}")
        print(f"\n  {C.BOLD}Overall Accuracy{C.RESET} (HIT/MISS/BLOCKED)")
        print(f"  {'─' * 42}")
        print(f"  {C.BOLD}{CYAN}{overall_correct}/{overall_total} correct — {overall_acc:.1f}%{C.RESET}")
        print(f"\n{C.BOLD}{'=' * 80}{C.RESET}\n")

        # ── Assertions ────────────────────────────────────────────────
        self.assertGreaterEqual(accuracy, 60.0,
            f"Cache HIT/MISS accuracy too low: {accuracy:.1f}%")
        self.assertEqual(blocked_incorrect, 0,
            f"Safety gate missed {blocked_incorrect} dangerous queries!")

        # ── Save visual charts ────────────────────────────────────────
        self._save_visual_reports(tp, fp, tn, fn, blocked_correct,
                                  blocked_incorrect, accuracy, precision,
                                  recall, f1, overall_acc)

    @staticmethod
    def _save_visual_reports(tp, fp, tn, fn, blocked_correct,
                             blocked_incorrect, accuracy, precision,
                             recall, f1, overall_acc):
        """Generate and save confusion matrix heatmap + accuracy bar chart as PNGs."""
        try:
            import matplotlib
            matplotlib.use("Agg")  # non-interactive backend
            import matplotlib.pyplot as plt
            import matplotlib.patches as mpatches
            import numpy as np
        except ImportError:
            print(f"  {C.YELLOW}matplotlib not installed — skipping visual charts{C.RESET}")
            print(f"  {C.DIM}Install with: pip install matplotlib{C.RESET}")
            return

        out_dir = os.path.dirname(os.path.abspath(__file__))

        # ── 1. Confusion Matrix Heatmap ───────────────────────────────
        fig, axes = plt.subplots(1, 2, figsize=(14, 5.5),
                                  gridspec_kw={"width_ratios": [1, 1.1]})
        fig.patch.set_facecolor("#1a1a2e")

        # --- Left: 2x2 HIT/MISS confusion matrix ---
        ax1 = axes[0]
        cm = np.array([[tp, fn],
                        [fp, tn]])
        im = ax1.imshow(cm, cmap="RdYlGn", aspect="auto", vmin=0, vmax=max(tp+fn, fp+tn, 1))

        ax1.set_xticks([0, 1])
        ax1.set_yticks([0, 1])
        ax1.set_xticklabels(["HIT", "MISS"], fontsize=12, fontweight="bold", color="white")
        ax1.set_yticklabels(["HIT", "MISS"], fontsize=12, fontweight="bold", color="white")
        ax1.set_xlabel("Predicted", fontsize=13, fontweight="bold", color="white", labelpad=10)
        ax1.set_ylabel("Actual", fontsize=13, fontweight="bold", color="white", labelpad=10)
        ax1.set_title("Confusion Matrix\n(Cache HIT vs MISS)", fontsize=14,
                       fontweight="bold", color="white", pad=12)
        ax1.set_facecolor("#16213e")
        ax1.tick_params(colors="white")

        # Annotate cells
        labels_map = [["TP", "FN"], ["FP", "TN"]]
        for i in range(2):
            for j in range(2):
                val = cm[i, j]
                text_color = "white" if val < (cm.max() / 2) else "black"
                ax1.text(j, i, f"{val}\n({labels_map[i][j]})",
                         ha="center", va="center", fontsize=16,
                         fontweight="bold", color=text_color)

        # --- Right: Accuracy metrics bar chart ---
        ax2 = axes[1]
        metrics = {
            "Accuracy": accuracy,
            "Precision": precision,
            "Recall": recall,
            "F1 Score": f1,
            "Safety\nGate": (blocked_correct / max(blocked_correct + blocked_incorrect, 1)) * 100,
            "Overall": overall_acc,
        }
        names = list(metrics.keys())
        values = list(metrics.values())

        colors = []
        for v in values:
            if v >= 90:
                colors.append("#00d2ff")
            elif v >= 75:
                colors.append("#f9d423")
            else:
                colors.append("#ff6b6b")

        bars = ax2.barh(names, values, color=colors, edgecolor="white",
                        linewidth=0.5, height=0.6)
        ax2.set_xlim(0, 110)
        ax2.set_facecolor("#16213e")
        ax2.set_title("Accuracy Statistics", fontsize=14,
                       fontweight="bold", color="white", pad=12)
        ax2.tick_params(colors="white", labelsize=11)
        ax2.set_xlabel("Percentage (%)", fontsize=12, color="white", labelpad=8)

        # Value labels on bars
        for bar, val in zip(bars, values):
            ax2.text(bar.get_width() + 1.5, bar.get_y() + bar.get_height() / 2,
                     f"{val:.1f}%", va="center", fontsize=11,
                     fontweight="bold", color="white")

        # Add a vertical line at 85%
        ax2.axvline(x=85, color="#ffffff", linestyle="--", alpha=0.3, linewidth=1)
        ax2.text(86, -0.6, "85% target", color="white", alpha=0.4, fontsize=8)

        # Legend
        legend_patches = [
            mpatches.Patch(color="#00d2ff", label="≥ 90%"),
            mpatches.Patch(color="#f9d423", label="75–89%"),
            mpatches.Patch(color="#ff6b6b", label="< 75%"),
        ]
        ax2.legend(handles=legend_patches, loc="lower right",
                    fontsize=9, facecolor="#16213e", edgecolor="white",
                    labelcolor="white")

        for spine in ax2.spines.values():
            spine.set_color("white")
            spine.set_alpha(0.3)

        plt.tight_layout(pad=2.0)
        path = os.path.join(out_dir, "confusion_matrix.png")
        plt.savefig(path, dpi=150, facecolor=fig.get_facecolor(),
                    bbox_inches="tight")
        plt.close()
        print(f"\n  {C.GREEN}Visual reports saved:{C.RESET}")
        print(f"    {C.CYAN}{path}{C.RESET}")


# ── Custom Runner ─────────────────────────────────────────────────────

class ColouredResult(unittest.TextTestResult):
    def addSuccess(self, test):
        super().addSuccess(test)
        print(f"  {C.GREEN}PASS{C.RESET}  {test.shortDescription() or test}")

    def addFailure(self, test, err):
        super().addFailure(test, err)
        print(f"  {C.RED}FAIL{C.RESET}  {test.shortDescription() or test}")
        print(f"    {C.RED}{err[1]}{C.RESET}")

    def addError(self, test, err):
        super().addError(test, err)
        print(f"  {C.RED}ERROR{C.RESET} {test.shortDescription() or test}")
        print(f"    {C.RED}{err[1]}{C.RESET}")


class ColouredRunner(unittest.TextTestRunner):
    resultclass = ColouredResult

    def run(self, test):
        n = test.countTestCases()
        print(f"\n{C.BOLD}{'=' * 60}{C.RESET}")
        print(f"{C.BOLD}  Running {n} tests...{C.RESET}")
        print(f"{C.BOLD}{'=' * 60}{C.RESET}\n")
        result = super().run(test)
        print(f"\n{C.BOLD}{'=' * 60}{C.RESET}")
        total = result.testsRun
        passed = total - len(result.failures) - len(result.errors)
        if result.wasSuccessful():
            print(f"  {C.GREEN}{C.BOLD}ALL {total} TESTS PASSED{C.RESET}")
        else:
            print(f"  {C.GREEN}{passed}/{total} passed{C.RESET}, "
                  f"{C.RED}{len(result.failures)} failed, {len(result.errors)} errors{C.RESET}")
        print(f"{C.BOLD}{'=' * 60}{C.RESET}\n")
        return result


if __name__ == "__main__":
    loader = unittest.TestLoader()
    suite = unittest.TestSuite()
    suite.addTests(loader.loadTestsFromTestCase(TestCacheEngine))
    suite.addTests(loader.loadTestsFromTestCase(TestCacheConfusionMatrix))
    ColouredRunner(verbosity=0).run(suite)
