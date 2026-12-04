# %%
import kaggle_benchmarks as kbench

# %%
@kbench.task(name="asr-research-v3-codex-mini-proxy-1204")
def probe(llm):
    reply = llm.prompt('Return the two Chinese characters 收到 and nothing else.', reasoning="none")
    kbench.assertions.assert_true("收到" in reply, expectation="Model response with reasoning disabled")

probe.run(kbench.llm)
