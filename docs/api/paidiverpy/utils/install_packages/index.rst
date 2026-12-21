paidiverpy.utils.install_packages
=================================

.. py:module:: paidiverpy.utils.install_packages

.. autoapi-nested-parse::

   Install custom-algorithm dependencies into the active Python environment.

   ..
       !! processed by numpydoc !!


Functions
---------

.. autoapisummary::

   paidiverpy.utils.install_packages.check_and_install_dependencies
   paidiverpy.utils.install_packages.is_package_installed


Module Contents
---------------

.. py:function:: check_and_install_dependencies(dependencies: str | collections.abc.Sequence[str] | None, dependencies_path: str | pathlib.Path | collections.abc.Sequence[str | pathlib.Path] | None) -> None

   
   Install custom-algorithm requirements before executing the algorithm.

   Requirements are passed to pip together so its resolver can enforce version
   constraints. Requirements files are delegated to pip's ``-r`` handling.















   ..
       !! processed by numpydoc !!

.. py:function:: is_package_installed(package_name: str) -> bool

   
   Check if the package is installed.

   :param package_name: The package name.
   :type package_name: str

   :returns: Whether the package is installed.
   :rtype: bool















   ..
       !! processed by numpydoc !!

