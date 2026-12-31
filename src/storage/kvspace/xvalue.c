#define KVLANG_XVALUE_IMPLEMENTATION
#include <kvlangxvalue/kvlangxvalue.h>
#include <deepx_heap_cuda.h>

enum { TENSOR_TYPE = 3 };
static const uint8_t handle_type[] = "[96]uint8";
_Static_assert(sizeof(deepx_cuda_handle) == 96, "CUDA handle size");

uint8_t *deepxNewXvalue(void *store, const void *key, uint64_t length,
                        const kvspace_anchor_t *anchor, uint32_t bytes, const char *langtype) {
    uint8_t *wire = kvlangXvalueNewKey(store, key, length, anchor, KVSPACE_KEY_SEGMENTS,
                                       NULL, bytes, langtype);
    return wire ? wire + KVSPACE_XVALUE_HEAD_LEN : NULL;
}

uint8_t *deepxXvalueBody(uint8_t *wire, uint64_t *length) {
    const kvspaceXvalueHead *head = (const kvspaceXvalueHead *)wire;
    if (kvspaceXvalueHeadStorage(head) != KVSPACE_STORAGE_INLINE || kvspaceXvalueHeadLen(head) > INT32_MAX)
        return NULL;
    *length = kvspaceXvalueHeadLen(head);
    return wire + KVSPACE_XVALUE_HEAD_LEN;
}

uint16_t deepxXvalueLangtype(const uint8_t *wire, const uint8_t **value) {
    return kvlangXvalueAttrLangtypeBounded(wire, INT32_MAX, value);
}

static kvspace_resource_identity_t device_identity(const deepx_cuda_handle *handle) {
    return (kvspace_resource_identity_t){
        .reclaimer = {handle->endpoint, sizeof handle->endpoint},
        .allocation = {handle->allocation, sizeof handle->allocation}
    };
}

static int release_device(void *context, const kvspace_resource_identity_t *identity) {
    (void)context;
    if (identity->reclaimer.length != sizeof(((deepx_cuda_handle *)0)->endpoint) ||
        identity->allocation.length != sizeof(((deepx_cuda_handle *)0)->allocation))
        return KVSPACE_INVALID;
    return deepxCudaRelease(identity->reclaimer.data, identity->allocation.data);
}

int deepxServeDeviceResources(void *store, const deepx_cuda_handle *handle) {
    return kvspaceServeResourceExtension(store, device_identity(handle).reclaimer, release_device, NULL);
}

int deepxBindDevice(void *store, const void *key, uint64_t length, const kvspace_anchor_t *anchor,
                    const deepx_cuda_handle *handle, const uint8_t *tensor_type, uint16_t tensor_length) {
    struct {
        kvspaceXvalueHead head;
        uint8_t attributes[UINT16_MAX];
    } value;
    value.head = (kvspaceXvalueHead){0};
    uint8_t *wire = (uint8_t *)&value;
    uint64_t written;
    if (kvspaceXvalueSetAttr(wire, sizeof value, KVLANG_XVALUE_ATTR_TAG_LANGTYPE,
                             handle_type, sizeof handle_type - 1, &written) ||
        kvspaceXvalueSetAttr(wire, sizeof value, TENSOR_TYPE, tensor_type, tensor_length, &written))
        return KVSPACE_INVALID;
    const kvspace_resource_t resource = {
        .identity = device_identity(handle),
        .descriptor = {handle, sizeof *handle},
        .attributes = {value.attributes, value.head.attrslen},
        .storage = KVSPACE_STORAGE_DEVICE_MEMORY
    };
    return kvspaceBindResource(store, key, length, anchor, KVSPACE_KEY_SEGMENTS, &resource, NULL);
}

int deepxReadDevice(void *store, const void *key, uint64_t length, const kvspace_anchor_t *anchor,
                    uint64_t *buffer, uint64_t capacity, uint64_t *required,
                    deepx_cuda_handle *handle, const uint8_t **tensor_type) {
    kvspace_resource_t resource;
    kvspaceXvalueHead *head = (void *)buffer;
    uint8_t *body = (uint8_t *)(head + 1);
    int status = kvspaceReadResource(store, key, length, anchor, KVSPACE_KEY_SEGMENTS,
                                     &resource, body, capacity - sizeof *head, required);
    *required += sizeof *head;
    if (status)
        return status;
    if (resource.storage != KVSPACE_STORAGE_DEVICE_MEMORY ||
        resource.descriptor.length != sizeof *handle ||
        resource.identity.reclaimer.length != sizeof handle->endpoint ||
        resource.identity.allocation.length != sizeof handle->allocation)
        return KVSPACE_INVALID;
    *handle = *(const deepx_cuda_handle *)resource.descriptor.data;
    if (memcmp(resource.identity.reclaimer.data, handle->endpoint, sizeof handle->endpoint) ||
        memcmp(resource.identity.allocation.data, handle->allocation, sizeof handle->allocation))
        return KVSPACE_INVALID;
    *head = (kvspaceXvalueHead){.bodylen = (const uint8_t *)resource.attributes.data - body,
                                .attrslen = resource.attributes.length};
    const uint8_t *wire = (const uint8_t *)head;
    const uint8_t *type;
    uint16_t tensor_length;
    if (kvlangXvalueAttrLangtype(wire, &type) != sizeof handle_type - 1 ||
        memcmp(type, handle_type, sizeof handle_type - 1) ||
        kvspaceXvalueGetAttr(wire, kvspaceXvalueHeadTotalLen(head), TENSOR_TYPE, tensor_type, &tensor_length) ||
        !tensor_length)
        return KVSPACE_INVALID;
    return tensor_length;
}
