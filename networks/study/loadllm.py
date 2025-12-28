from  langchain.llms import  LlamaCpp
from  langchain.callbacks.manager import  CallbackManager
from langchain.callbacks.streaming_stdout import \
StreamingStdOutCallbackHandler
model_path = 'yi-chat-6B-GGUF/yi-chat-6b.f16.gguf'
class Loadllm:
    @staticmethod
    def load_llm():
        callback_manager = CallbackManager([StreamingStdOutCallbackHandler()])
        llm = LlamaCpp(
            model_path=model_path,
            n_gpu_layers = 40,
            n_batch = 512,
            n_ctx = 2048,
            f16_kv = True,
            callback_manager=callback_manager,
            verbose = True,
        )
        return llm