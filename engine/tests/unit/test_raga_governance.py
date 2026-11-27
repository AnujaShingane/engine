from app.knowledge.loader import KnowledgeBase
from app.services.raga_service import RagaService


def test_without_a_mapping_nothing_is_recommended():
    """No therapist-provided chakra->raga table loaded => no invented candidates (original governance rule)."""
    kb = KnowledgeBase().load_directory('knowledge_base/ANAHAT_KnowledgeBase_v3')
    out = RagaService(kb, mapping={"ragas": []}).candidates(approved_chakras=['Root Chakra'])
    assert out['candidates'] == [] and out['status'] == 'NO_MATCH'
    svc = RagaService(kb, mapping_path='/nonexistent.json')
    svc.mapping = None
    out = svc.candidates(approved_chakras=['Root Chakra'])
    assert out['candidates'] == [] and 'No validated chakra-to-raga mapping' in out['governance_notes'][0]
