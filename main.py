import asyncio
import logging
from dotenv import load_dotenv

# Load environment variables before anything else
load_dotenv()

# Set up logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)-8s]  %(name)s: %(message)s",
    datefmt="%H:%M:%S"
)
logger = logging.getLogger(__name__)

from pipecat.workers.runner import WorkerRunner
from pipecat.pipeline.worker import PipelineWorker

from pipeline.pipeline_config import build_pipeline
from bot_agents.booking import BookingAgent
import config

async def main():
    print("==================================================================")
    print("|       Medical Appointment Voice Agent  -  Single Agent Edition   |")
    print("==================================================================")
    print("|  Runner  : Pipecat WorkerRunner (1.3.0)                          |")
    print("|  Agent   : Clinic Agent (Joanna)                                 |")
    print("|  LLM     : DeepSeek-V3  via DeepInfra                            |")
    print("==================================================================\n")

    # The runner holds the shared bus and registry
    runner = WorkerRunner()

    # 1. Build the main transport pipeline (Mic -> VAD -> STT -> Bridge -> Speakers)
    from pipecat.pipeline.task import PipelineParams
    pipeline, transport = build_pipeline(runner.bus)
    
    # Wrap it in a PipelineWorker so it can be managed by the runner
    main_worker = PipelineWorker(
        pipeline, 
        name="main_pipeline",
        params=PipelineParams(allow_interruptions=True, enable_metrics=True)
    )

    # 2. Instantiate our Specialized Agents
    booking = BookingAgent()

    # 3. Add everyone to the runner
    await runner.add_workers(main_worker, booking)

    @runner.event_handler("on_ready")
    async def on_ready(runner):
        logger.info("🎤 System ready, starting conversation...")
        
        # Inject an initial system message to make the agent greet
        await booking.on_activated({
            "messages": [{"role": "system", "content": "The user has joined. Give a short, warm greeting."}],
            "run_llm": True
        })

    # Run everything (blocks until all agents are completed or shutdown)
    await runner.run()

if __name__ == "__main__":
    asyncio.run(main())
