; Tree-sitter Python Migration Rules (.scm)
; Compatible with repo-surgeon-agent SExprQuery engine and standard tree-sitter-python

; Rule 1: pydantic_v1_dict_to_model_dump
(call
  function: (attribute
    object: (_) @receiver
    attribute: (identifier) @method)
  (#eq? @method "dict")) @target_call

; Rule 2: pydantic_v1_parse_obj_to_model_validate
(call
  function: (attribute
    object: (_) @cls
    attribute: (identifier) @method)
  (#eq? @method "parse_obj")) @target_call

; Rule 3: pydantic_v1_json_to_model_dump_json
(call
  function: (attribute
    object: (_) @receiver
    attribute: (identifier) @method)
  (#eq? @method "json")) @target_call

; Rule 4: legacy_typing_import
(import_from_statement
  module_name: (dotted_name) @module
  (#eq? @module "typing")) @import_stmt

; Rule 5: collections_abc_import
(import_from_statement
  module_name: (dotted_name) @module
  (#eq? @module "collections")) @import_stmt

; Rule 6: deprecated_unittest_assertions
(call
  function: (attribute
    object: (identifier) @self_obj
    attribute: (identifier) @method)
  (#eq? @self_obj "self")
  (#match? @method "^assert(Equals|NotEquals|AlmostEquals|NotAlmostEquals|RegexpMatches|RaisesRegexp)$")) @assert_call

; Rule 7: pydantic_v1_validator_decorator
(decorator
  (call
    function: (identifier) @dec_name)
  (#eq? @dec_name "validator")) @decorator_node

; Rule 8: pydantic_v1_inner_config_class
(class_definition
  name: (identifier) @cls_name
  (#eq? @cls_name "Config")) @config_class
