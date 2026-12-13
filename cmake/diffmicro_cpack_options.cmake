# CPack per-generator settings (CPACK_PROJECT_CONFIG_FILE of cmake/diffmicro_package.cmake), read when cpack runs.
# DEB: the self-contained tree (programs, bundled libraries, Qt plugins) goes under /opt/diffmicro, not into /usr
# (the bundled libraries must not mix with the system's).
if(CPACK_GENERATOR STREQUAL "DEB")
  set(CPACK_PACKAGING_INSTALL_PREFIX "/opt/diffmicro")
endif()
