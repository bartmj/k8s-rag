from uuid import uuid4

from qdrant_client import QdrantClient
from qdrant_client.models import Distance, PointStruct, VectorParams
from tqdm import tqdm

from app.config import QDRANT_API_KEY, QDRANT_COLLECTION, QDRANT_URL


# zarządza kolekcją Qdrant
class VectorStore:
    def __init__(self):
        self.client = QdrantClient(
            url=QDRANT_URL,
            api_key=QDRANT_API_KEY,
            timeout=60.0,
        )
        self.collection = QDRANT_COLLECTION

    # tworzy kolekcję od nowa
    def recreate_collection(self, vector_size: int) -> None:
        self.client.recreate_collection(
            collection_name=self.collection,
            vectors_config=VectorParams(
                size=vector_size,
                distance=Distance.COSINE,
            ),
        )

    # zapisuje chunki i embeddingi do kolekcji
    def upsert_chunks(
        self,
        chunks: list[dict],
        vectors: list[list[float]],
        batch_size: int = 100,
    ) -> None:
        points = []

        for chunk, vector in zip(chunks, vectors):
            points.append(
                PointStruct(
                    id=str(uuid4()),
                    vector=vector,
                    payload={
                        "text": chunk["text"],
                        **chunk["metadata"],
                    },
                )
            )

        for i in tqdm(
            range(0, len(points), batch_size),
            desc="uploading batches",
        ):
            batch = points[i:i + batch_size]

            self.client.upsert(
                collection_name=self.collection,
                points=batch,
            )