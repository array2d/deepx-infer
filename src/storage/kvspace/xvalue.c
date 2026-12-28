#define KVLANG_XVALUE_IMPLEMENTATION
#include <kvlangxvalue/kvlangxvalue.h>

enum { ATTRIBUTE_HEADER_LENGTH = 3, TENSOR_TYPE = 3 };

uint8_t *deepxNewXvalue(void *store, const void *key, uint64_t length,
                        const kvspace_anchor_t *anchor, uint32_t bytes,
                        const char *langtype, const uint8_t *tensor_type,
                        uint16_t tensor_length) {
    if (!tensor_type) {
        uint8_t *wire = kvlangXvalueNewKey(store, key, length, anchor, KVSPACE_KEY_SEGMENTS,
                                           NULL, bytes, langtype);
        return wire ? wire + KVSPACE_XVALUE_HEAD_LEN : NULL;
    }
    const uint64_t type_size = ATTRIBUTE_HEADER_LENGTH + strlen(langtype);
    const uint64_t attributes = type_size + ATTRIBUTE_HEADER_LENGTH + tensor_length;
    uint64_t offset;
    if (kvspaceRealloc(store, key, length, anchor, KVSPACE_KEY_SEGMENTS,
                       bytes, attributes, &offset) != KVSPACE_OK)
        return NULL;
    uint8_t *wire = kvspaceXvalueInProcessAddress(store) + offset;
    kvspaceXvalueHead *head = (kvspaceXvalueHead *)wire;
    const uint64_t capacity = kvspaceXvalueHeadTotalLen(head);
    kvspaceXvalueHeadSetAttrsLen(head, type_size);
    uint64_t written;
    if (kvlangxvalueWriteLangtype(wire, bytes, 0, langtype) ||
        kvspaceXvalueSetAttr(wire, capacity, TENSOR_TYPE, tensor_type, tensor_length, &written) ||
        kvspaceXvalueHeadSetStorage(head, KVSPACE_STORAGE_DEVICE_MEMORY)) {
        kvspaceFree(store, key, length, anchor, KVSPACE_KEY_SEGMENTS);
        return NULL;
    }
    return wire + KVSPACE_XVALUE_HEAD_LEN;
}

uint8_t *deepxXvalueBody(uint8_t *wire, uint8_t storage, uint64_t *length) {
    const kvspaceXvalueHead *head = (const kvspaceXvalueHead *)wire;
    if (kvspaceXvalueHeadStorage(head) != storage || kvspaceXvalueHeadLen(head) > INT32_MAX)
        return NULL;
    *length = kvspaceXvalueHeadLen(head);
    return wire + KVSPACE_XVALUE_HEAD_LEN;
}

uint16_t deepxXvalueAttribute(const uint8_t *wire, uint8_t tag, const uint8_t **value) {
    const uint64_t total = kvspaceXvalueHeadTotalLen((const kvspaceXvalueHead *)wire);
    if (total > INT32_MAX)
        return 0;
    if (tag == KVLANG_XVALUE_ATTR_TAG_LANGTYPE)
        return kvlangXvalueAttrLangtypeBounded(wire, total, value);
    uint16_t length;
    return kvspaceXvalueGetAttr(wire, total, tag, value, &length) ? 0 : length;
}
