// Copyright (c) 2026, Lu Lu
// Modified by SimpleBright_Man 2026

#pragma once

#include <acl/acl.h>
#include "shmem.h"
#include <sstream>
#include <stdexcept>
#include <string>

// 将 ACL 调用的错误码转换为包含操作名称的异常。
inline void CheckAclStatus(aclError status, const char* expression, const char* file, int line)
{
    if (status == ACL_SUCCESS) {
        return;
    }
    std::ostringstream oss;
    oss << "ACL call failed: " << expression << ", status=" << status << ", location=" << file << ':' << line;
    throw std::runtime_error(oss.str());
}

// 将 SHMEM 失败状态和对应操作一并报告给主机调用方。
inline void CheckShmemStatus(int status, const char* expression, const char* file, int line)
{
    if (status == ACLSHMEM_SUCCESS) {
        return;
    }
    std::ostringstream oss;
    oss << "CANN SHMEM call failed: " << expression << ", status=" << status << ", location=" << file << ':' << line;
    throw std::runtime_error(oss.str());
}

#define ASCEND_DEEPEP_CHECK_ACL(expr) CheckAclStatus((expr), #expr, __FILE__, __LINE__)
#define ASCEND_DEEPEP_CHECK_SHMEM(expr) CheckShmemStatus((expr), #expr, __FILE__, __LINE__)
