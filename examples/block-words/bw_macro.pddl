(define (domain block-words-macro)
  (:requirements :strips :typing :equality)
  (:types block)

  (:predicates
    (on ?x ?y - block)
    (ontable ?x - block)
    (clear ?x - block)
    (handempty)
    (holding ?x - block)
  )

  (:action move-table-to-block
    :parameters (?x ?y - block)
    :precondition (and
      (ontable ?x)
      (clear ?x)
      (clear ?y)
      (not (= ?x ?y))
    )
    :effect (and
      (not (ontable ?x))
      (not (clear ?y))
      (on ?x ?y)
    )
  )

  (:action move-block-to-table
    :parameters (?x ?y - block)
    :precondition (and
      (on ?x ?y)
      (clear ?x)
      (not (= ?x ?y))
    )
    :effect (and
      (not (on ?x ?y))
      (clear ?y)
      (ontable ?x)
    )
  )
  (:action move-block-to-block
    :parameters (?x ?y ?z - block)
    :precondition (and
      (on ?x ?y)
      (clear ?x)
      (clear ?z)
      (not (= ?x ?y))
      (not (= ?x ?z))
      (not (= ?y ?z))
    )
    :effect (and
      (not (on ?x ?y))
      (clear ?y)
      (not (clear ?z))
      (on ?x ?z)
    )
  )
)