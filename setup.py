import shutil
from os import path
from setuptools import find_packages, setup
import os 


dir_path = path.dirname(path.realpath(__file__))

with open(path.join(dir_path,'version.txt'),'r') as f:
    ver = f.read()


setup(
    name='moyra',
    packages=find_packages(include=['moyra','moyra.*']),
    version=ver,
    description='Generate Multi-body Symbolic and Numeric Equations of Motion',
    long_description = open(path.join(dir_path,'README.md')).read(),
    long_description_content_type="text/markdown",
    author='Fintan Healy',
    author_email = 'fintan.healy@bristol.ac.uk',
    url='https://github.com/fh9g12/moyra',
    license='MIT',
    install_requires=['sympy','numpy','scipy'],
    extras_require={'compiled': ['jax']},  # moyra.compiled only
)

