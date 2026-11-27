from app.knowledge.loader import KnowledgeBase
from app.services.raga_service import RagaService


def _kb():
    return KnowledgeBase().load_directory('knowledge_base/ANAHAT_KnowledgeBase_v3')


def test_raga_layer_blocks_when_no_mapping_is_loaded():
    """No therapist-provided chakra->raga table => no invented candidates."""
    svc = RagaService(_kb(), mapping_path='/nonexistent.json')
    svc.mapping = None
    result = svc.candidates(approved_chakras=['Heart Chakra'])
    assert not result['candidates']
    assert result['status'] == 'NO_APPROVED_RAGA_MAPPING'


def test_raga_layer_uses_the_therapist_table_and_requires_review():
    result = RagaService(_kb()).candidates(approved_chakras=['Heart Chakra'])
    assert result['status'] == 'AVAILABLE' and result['candidates']
    assert all(c['requires_therapist_review'] for c in result['candidates'])
    assert all('Heart Chakra' in c['chakras'] for c in result['candidates'])
