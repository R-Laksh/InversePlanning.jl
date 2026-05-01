(define (domain doors-keys-gems-agent)
  (:requirements :fluents :adl :typing :negative-preconditions)
  (:types loc key gem door - object)
  (:predicates 
    (at-agent ?l - loc)
    (at-item ?i - object ?l - loc)
    (conn ?l1 - loc ?l2 - loc)
    (has ?i - object)
    (locked ?d - door)
    (offgrid ?i - object)
  )
  (:functions 
    (xpos) (ypos) - integer
    (xloc ?o - object) (yloc ?o - object) - integer
    (loc-x ?l - loc) (loc-y ?l - loc) - integer
  )
  
  (:action move
    :parameters (?from - loc ?to - loc)
    :precondition (and (at-agent ?from) (conn ?from ?to)
                       (not (exists (?d - door) (and (at-item ?d ?to) (locked ?d)))))
    :effect (and (not (at-agent ?from)) (at-agent ?to)
                 (assign (xpos) (loc-x ?to)) (assign (ypos) (loc-y ?to)))
  )
  
  (:action pickup-key
    :parameters (?l - loc ?k - key)
    :precondition (and (at-agent ?l) (at-item ?k ?l) (not (has ?k)))
    :effect (and (has ?k) (offgrid ?k) (not (at-item ?k ?l)))
  )

  (:action pickup-gem
    :parameters (?l - loc ?g - gem)
    :precondition (and (at-agent ?l) (at-item ?g ?l) (not (has ?g)))
    :effect (and (has ?g) (offgrid ?g) (not (at-item ?g ?l)))
  )

  (:action unlock
    :parameters (?k - key ?d - door ?l-agent - loc ?l-door - loc)
    :precondition (and (has ?k) (locked ?d) (at-agent ?l-agent) 
                       (at-item ?d ?l-door) (conn ?l-agent ?l-door))
    :effect (and (not (has ?k)) (not (locked ?d)))
  )
)